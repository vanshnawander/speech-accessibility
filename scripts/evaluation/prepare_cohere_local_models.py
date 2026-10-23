"""Preserve epoch-three export and merge the verified epoch-five LoRA locally on CPU."""
import hashlib,json,os
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cohere_decoding_local_20261020'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    pending=path.with_suffix(path.suffix+'.next');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def main():
    import torch
    from transformers import CohereAsrForConditionalGeneration,AutoProcessor
    from peft import PeftModel
    torch.set_num_threads(2)
    models=OUT/'models';models.mkdir(exist_ok=True)
    source=ROOT/'trained_models/cohere_transcribe/cohere_lora_20261014_v1/best_wer/base_model'
    target=models/'epoch_03';target.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in ('.json','.model','.safetensors'):
            dest=target/path.name
            if not dest.exists():os.link(path,dest)
    expected3='142e6a67d2e491f8a5c76c5cd50eb013731f38907293f6d13f058005d13d6413'
    assert sha(target/'model.safetensors')==expected3
    write(target/'export.json',{'epoch':3,'step':11044,'weights_sha256':expected3,'source':'Existing full-Dev-scored merged BF16 export; hardlinked locally, unchanged'})
    print(json.dumps({'event':'epoch3_verified','sha256':expected3}),flush=True)
    while not (OUT/'inputs/epoch5_adapter_identity.json').exists():time.sleep(3)
    identity=json.loads((OUT/'inputs/epoch5_adapter_identity.json').read_text())
    adapter=Path(identity['directory'])
    expected5='0096843583efd721b8d398a012496f3805183a3e48eb4c48bff3f8d014a2e1e3'
    assert sha(adapter/'adapter_model.safetensors')==identity['adapter_sha256']==expected5
    destination=models/'epoch_05'
    if (destination/'export.json').exists():
        previous=json.loads((destination/'export.json').read_text());assert sha(destination/'model.safetensors')==previous['weights_sha256'];return
    base=ROOT/'cohere-transcribe'
    expected_base='987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a'
    assert sha(base/'model.safetensors')==expected_base
    print(json.dumps({'event':'merging_epoch5_on_cpu'}),flush=True)
    started=time.time()
    model=CohereAsrForConditionalGeneration.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,autocast_adapter_dtype=True).eval()
    adapter_parameters=sum(p.numel() for n,p in model.named_parameters() if 'lora_' in n)
    assert adapter_parameters==65798144
    model=model.merge_and_unload(safe_merge=True)
    assert not any('lora_' in n for n,_ in model.named_parameters())
    assert sum(p.numel() for p in model.parameters())==2065647872
    pending=models/'epoch_05.building';pending.mkdir(exist_ok=True)
    model.save_pretrained(pending,max_shard_size='12GB')
    AutoProcessor.from_pretrained(base,local_files_only=True).save_pretrained(pending)
    write(pending/'export.json',{'epoch':5,'step':18411,'base_sha256':expected_base,'adapter_sha256':expected5,
        'weights_sha256':sha(pending/'model.safetensors'),'parameters':2065647872,
        'source_hf':{'repo_id':identity['repo_id'],'revision':identity['revision']},
        'merge':'BF16 base + FP32 adapters, PEFT safe_merge on local CPU; no quantization',
        'merge_seconds':time.time()-started,'historical_full_dev_scores_apply_to':'Unmerged FP32-adapter checkpoint only; this merged export requires its own evaluation'})
    pending.rename(destination)
    print(json.dumps({'event':'epoch5_merged_verified','seconds':time.time()-started,'sha256':sha(destination/'model.safetensors')}),flush=True)


if __name__=='__main__':main()
