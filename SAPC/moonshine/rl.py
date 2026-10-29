"""Reinforcement learning on transcription accuracy (sequence-level policy gradient).

Teacher forcing optimizes next-token likelihood given the *correct* previous tokens. At
test time the model conditions on its own previous tokens, and is scored by word errors.
RL closes that gap: the model transcribes Train audio itself, each transcript is scored
against the references, and better-than-average transcripts are made more likely.

One RL update on a microbatch of recordings:
  1. Run the audio encoder once per recording (with gradient). Everything below reuses its
     output: sampling, scoring, the reference model's scoring and the anchor each only run
     the decoder. For Cohere, whose 48-layer encoder holds most of the parameters, this is
     the difference between 1 and 2k+2 encoder passes per recording.
  2. Sample `samples_per_recording` (k) transcripts per recording from the current model
     (temperature 1, no beam search), starting from the family's decoder prompt.
  3. Reward each transcript: minus its error rate against the best of the two normalized
     references, with extra penalties for empty and runaway (no EOS) outputs.
  4. Subtract a KL penalty that keeps the policy near a frozen reference model, so the
     model can't drift into strange outputs that happen to score well.
  5. Advantage = reward minus the mean reward of the *other* samples of the same
     recording (RLOO, Ahmadian et al. 2024). No learned critic.
  6. Policy-gradient loss: -advantage x log-probability of the sampled tokens (summed, the
     standard estimator, or averaged per transcript).
  7. Anchors, as in Kyutai's reward fine-tuning: teacher-forced cross-entropy on the
     reference transcript (optionally plus distillation), computed on the same encoder output.

References: RLOO https://arxiv.org/abs/2402.14740 ; MWER training for ASR
https://arxiv.org/abs/1712.01818 ; Kyutai Pocket TTS reward fine-tuning.
"""
import copy
from dataclasses import dataclass

import torch
from rapidfuzz.distance import Levenshtein

from .losses import selected_token_logprobs
from .text import normalize_hypothesis


@dataclass
class RLSettings:
    samples_per_recording: int = 2   # >= 2 so every recording has a leave-one-out baseline
    kl_weight: float = 0.02          # reward penalty per unit of KL to the reference model
    empty_penalty: float = 0.5
    capped_penalty: float = 0.25     # transcript never produced EOS
    cer_weight: float = 0.3          # character errors refine the word-level reward
    ce_anchor: float = 0.1           # weight of the teacher-forced anchor loss
    max_new_tokens_per_second: float = 8.0
    advantage_clip: float = 5.0
    # 'sum': summed log-probability including EOS (the standard REINFORCE/RLOO estimator).
    # 'mean': mean log-probability per transcript (each transcript counts once; a heuristic
    #         whose gradients are ~length times smaller, so it tolerates a higher learning rate).
    logprob_reduction: str = 'sum'
    reference_dtype: str = 'bfloat16'  # read by the trainer when loading the reference model
    # Only recordings whose k samples differ in reward carry a policy gradient. With a strong
    # model most groups are identical; signal_only skips the gradient passes for those (the
    # anchor still trains on the whole batch), so a bigger batch costs little extra.
    signal_only: bool = False

    @classmethod
    def from_config(cls, config):
        return cls(**config.get('rl', {}))


def transcript_reward(hypothesis_text, references, settings, capped):
    """Reward and diagnostics for one sampled transcript (higher is better)."""
    hypothesis = normalize_hypothesis(hypothesis_text)
    words = hypothesis.split()
    best = None
    for reference in references:
        ref_words = reference.split()
        if not ref_words:
            continue
        word_errors = Levenshtein.distance(words, ref_words) / len(ref_words)
        char_errors = Levenshtein.distance(hypothesis, reference) / max(1, len(reference))
        reward = -(word_errors + settings.cer_weight * char_errors)
        if best is None or reward > best[0]:
            best = (reward, word_errors, char_errors)
    if best is None:
        # Both references normalize to nothing (e.g. "(Uh uh uh)."): the official scorer
        # expects an empty transcript, so empty is correct and any words count as one error.
        error = 1.0 if words else 0.0
        return -error, {'wer': error, 'cer': error, 'empty': not words, 'capped': capped}
    reward, word_errors, char_errors = best
    if not words:
        reward -= settings.empty_penalty
    if capped:
        reward -= settings.capped_penalty
    return reward, {'wer': word_errors, 'cer': char_errors, 'empty': not words, 'capped': capped}


def response_mask_for(responses, eos_id):
    """True for every response token up to and including the first EOS."""
    is_eos = responses.eq(eos_id)
    return (is_eos.cumsum(dim=-1) - is_eos.long()).eq(0)


def clone_encoder_output(encoder_output, index=None, detach=False):
    """A copy of an encoder output, optionally row-indexed and detached.

    Keeps the encoder's own output class: both families return a subclass of BaseModelOutput
    whose `attention_mask` (the mask at the encoder's frame rate) the decoder reads.
    """
    fields = {}
    for key in ('last_hidden_state', 'attention_mask'):
        value = getattr(encoder_output, key, None)
        if value is None:
            continue
        if index is not None:
            value = value.index_select(0, index)
        fields[key] = value.detach() if detach else value
    return type(encoder_output)(**fields)


def expand(encoder_output, audio_mask, k):
    """Repeat each recording's encoder states k times (once per sampled transcript)."""
    index = torch.arange(encoder_output.last_hidden_state.shape[0], device=audio_mask.device).repeat_interleave(k)
    return clone_encoder_output(encoder_output, index), audio_mask.index_select(0, index)


def response_logprobs(model, encoder_output, audio_mask, sequences, prefix, mask, autocast, stable=False):
    """log p(token) for the response part of each sampled sequence, decoder-only.

    stable: use the margin-based log-softmax of losses.py (config "stable_losses").
    """
    decoder_inputs = sequences[:, :-1]
    # The decoder sees the prompt plus every sampled token up to and including the first EOS.
    attention = torch.cat([torch.ones((len(sequences), prefix), dtype=torch.bool, device=sequences.device),
                           mask[:, :-1]], dim=1)
    with autocast:
        logits = model(encoder_outputs=encoder_output, attention_mask=audio_mask, decoder_input_ids=decoder_inputs,
                       decoder_attention_mask=attention.long(), use_cache=False).logits
    return selected_token_logprobs(logits[:, prefix - 1:], sequences[:, prefix:], stable=stable)


class RLStep:
    """Computes the RL loss for microbatches; the trainer owns the optimizer step."""

    def __init__(self, model, reference, processor, family, config, autocast_factory):
        """reference: the frozen starting policy (loaded from config['init'] by the trainer,
        so it stays the same across resumes), already on the right device and dtype."""
        self.model = model
        self.reference = reference.eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)
        self.processor = processor
        self.family = family
        self.settings = RLSettings.from_config(config)
        if self.settings.samples_per_recording < 2:
            raise ValueError('RLOO needs at least 2 samples per recording')
        self.autocast_factory = autocast_factory
        self.stable_losses = config.get('stable_losses', False)

    def sampling_config(self):
        """Plain ancestral sampling: no beam search, top-k/top-p or repetition tricks."""
        config = copy.deepcopy(self.model.generation_config)
        overrides = {'do_sample': True, 'num_beams': 1, 'temperature': 1.0, 'top_k': 0, 'top_p': 1.0,
                     'repetition_penalty': 1.0, 'no_repeat_ngram_size': 0, 'max_length': None}
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    def loss(self, batch, rows, anchor_loss):
        """RL loss for one microbatch (call .backward() on it), plus diagnostics.

        batch: device tensors from the family's make_batch; rows: the matching manifest rows
        (refs, duration); anchor_loss: function(batch, encoder_outputs) -> teacher-forced loss.
        """
        settings, family, k = self.settings, self.family, self.settings.samples_per_recording
        eos = family.eos_id(self.model)
        encoder_inputs = {key: batch[key] for key in family.encoder_keys if key in batch}
        audio_mask = encoder_inputs['attention_mask']
        prompt = family.prompt(batch).to(audio_mask.device)
        prefix = prompt.shape[1]
        longest = max(float(row['duration']) for row in rows)
        max_new_tokens = int(16 + settings.max_new_tokens_per_second * longest)

        # 1. Encoder once, with gradient; a detached copy serves sampling.
        self.model.train()
        with self.autocast_factory():
            encoder_output = self.model.get_encoder()(**encoder_inputs)
        detached = clone_encoder_output(encoder_output, detach=True)
        full_encoder_output = encoder_output  # the anchor uses every recording

        # 2. Sample k transcripts per recording.
        self.model.eval()
        with torch.no_grad(), self.autocast_factory():
            sequences = self.model.generate(encoder_outputs=detached, attention_mask=audio_mask, decoder_input_ids=prompt,
                                            generation_config=self.sampling_config(), max_new_tokens=max_new_tokens,
                                            num_return_sequences=k, use_cache=True)
        self.model.train()
        if not torch.equal(sequences[:, :prefix], prompt.repeat_interleave(k, dim=0)):
            raise RuntimeError('generate() did not return the decoder prompt as the sequence prefix')
        responses = sequences[:, prefix:]
        mask = response_mask_for(responses, eos)

        # 3. Rewards from the decoded text.
        texts = self.processor.batch_decode(responses, skip_special_tokens=True)
        rewards, records = [], []
        for index, text in enumerate(texts):
            capped = not bool(responses[index].eq(eos).any())
            reward, record = transcript_reward(text, rows[index // k]['refs'], settings, capped)
            rewards.append(reward)
            records.append(record)
        rewards = torch.tensor(rewards, device=sequences.device)
        n_recordings = len(rows)
        total_with_signal = int((rewards.view(-1, k).max(dim=1).values > rewards.view(-1, k).min(dim=1).values).sum())

        # Optionally drop recordings whose k rewards are all equal: zero advantage, zero gradient.
        kept = torch.arange(n_recordings, device=sequences.device)
        if settings.signal_only:
            grouped_rewards = rewards.view(-1, k)
            kept = torch.nonzero(grouped_rewards.max(dim=1).values > grouped_rewards.min(dim=1).values).squeeze(1)
            if len(kept) == 0:
                kept = torch.arange(min(1, n_recordings), device=sequences.device)  # keep the graph alive
            sample_index = (kept[:, None] * k + torch.arange(k, device=kept.device)).reshape(-1)
            sequences, mask, rewards = sequences[sample_index], mask[sample_index], rewards[sample_index]
            records = [records[i] for i in sample_index.tolist()]
            encoder_output = clone_encoder_output(encoder_output, kept)
            audio_mask = audio_mask.index_select(0, kept)
            encoder_inputs = {key: value.index_select(0, kept) for key, value in encoder_inputs.items()}

        # 4. Log-probabilities under the policy (with gradient) and the reference (without), decoder only.
        policy_states, mask_k = expand(encoder_output, audio_mask, k)
        policy_logprobs = response_logprobs(self.model, policy_states, mask_k, sequences, prefix, mask,
                                            self.autocast_factory(), stable=self.stable_losses)
        with torch.no_grad(), self.autocast_factory():
            reference_encoder = self.reference.get_encoder()(**encoder_inputs)
            reference_states, _ = expand(reference_encoder, audio_mask, k)
            reference_logprobs = response_logprobs(self.reference, reference_states, mask_k, sequences, prefix, mask,
                                                   self.autocast_factory(), stable=self.stable_losses)
        token_counts = mask.sum(dim=-1).clamp_min(1)
        kl = ((policy_logprobs.detach() - reference_logprobs) * mask).sum(dim=-1) / token_counts
        returns = rewards - settings.kl_weight * kl

        # 5. Leave-one-out baseline within each recording's group of k samples.
        grouped = returns.view(-1, k)
        baseline = (grouped.sum(dim=1, keepdim=True) - grouped) / (k - 1)
        advantages = (grouped - baseline).reshape(-1)
        # RMS over the *whole* batch (zero-advantage recordings included), so signal_only changes
        # which recordings are scored but not the size of the update.
        scale = (advantages.square().sum() / (n_recordings * k)).sqrt().clamp_min(0.1)
        advantages = (advantages / scale).clamp(-settings.advantage_clip, settings.advantage_clip).detach()

        # 6. Policy gradient, plus 7. the anchor on the same encoder output.
        if settings.logprob_reduction == 'sum':
            sequence_logprob = (policy_logprobs * mask).sum(dim=-1)
        elif settings.logprob_reduction == 'mean':
            sequence_logprob = (policy_logprobs * mask).sum(dim=-1) / token_counts
        else:
            raise ValueError(f'Unknown logprob_reduction {settings.logprob_reduction!r}')
        # Normalize by the full batch size, so dropping zero-signal recordings does not inflate the step.
        policy_loss = -(advantages * sequence_logprob).sum() / (n_recordings * k)
        anchor = anchor_loss(batch, full_encoder_output)
        total = policy_loss + settings.ce_anchor * anchor

        n = len(records)
        stats = {'reward': float(rewards.mean()), 'sample_wer': sum(r['wer'] for r in records) / n,
                 'sample_cer': sum(r['cer'] for r in records) / n,
                 'empty_samples': sum(r['empty'] for r in records), 'capped_samples': sum(r['capped'] for r in records),
                 'kl_to_reference': float(kl.mean()), 'policy_loss': float(policy_loss.detach()),
                 'anchor_loss': float(anchor.detach()), 'sampled_tokens': int(mask.sum()),
                 'recordings_with_signal': total_with_signal, 'recordings_scored': len(kept)}
        return total, stats
