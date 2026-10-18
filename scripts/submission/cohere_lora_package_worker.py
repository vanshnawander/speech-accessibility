"""Package the actual merged/evaluated Cohere checkpoint and validate extracted ZIP."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import cohere_lora_worker as worker


def package(commit,selection,epoch):
    import torch
    from transformers import AutoProcessor
    from cohere_decoding import reassemble_english
    checkpoint=worker.ROOT/'merged'/f'epoch_{epoch:02d}'
    metric_path=worker.ROOT/'evaluations'/f'merged_epoch_{epoch:02d}_full/full/results.json'
    metrics=json.loads(metric_path.read_text())
    digest=worker.sha256(checkpoint/'model.safetensors')
    if metrics['records']!=47929 or metrics['config']['merged_weights_sha256']!=digest:
        raise RuntimeError('Complete official scoring of these actual merged weights is required')
    out=worker.ROOT/'submissions'/selection; out.mkdir(parents=True,exist_ok=True)
    assets={p.name:p for p in checkpoint.iterdir() if p.is_file() and p.suffix in ('.json','.model','.safetensors') and p.name!='export.json'}
    required={'config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json'}
    if not required<=set(assets) or not {'processor_config.json','preprocessor_config.json'}.intersection(assets):
        raise RuntimeError('Incomplete self-contained checkpoint')
    members={name:Path('/app/submission')/name for name in ('model.py','setup.sh','cohere_decoding.py')}
    members.update({'base_model/'+name:path for name,path in assets.items()})
    provenance={'selection':selection,'epoch':epoch,'model':worker.base.MODEL_ID,'revision':worker.base.REVISION,
                'weights_sha256':digest,'official_dev':metrics,'precision':'BF16 merged weights + BF16 autocast'}
    worker.write_json(out/'provenance.json',provenance); members['provenance.json']=out/'provenance.json'
    hashes={name:worker.sha256(path) for name,path in members.items()}
    archive=out/f'cohere_lora_{selection}_track1.zip'; pending=archive.with_suffix('.zip.next')
    with zipfile.ZipFile(pending,'w',zipfile.ZIP_STORED,allowZip64=True,strict_timestamps=False) as bundle:
        for name,path in members.items():
            if name=='setup.sh':
                entry=zipfile.ZipInfo(name); entry.create_system=3; entry.external_attr=0o100755<<16
                bundle.writestr(entry,path.read_bytes())
            else: bundle.write(path,name)
    with tempfile.TemporaryDirectory() as temporary:
        extracted=Path(temporary)
        with zipfile.ZipFile(pending) as bundle:
            if set(bundle.namelist())!=set(members) or len(bundle.namelist())!=len(members) or bundle.testzip():
                raise RuntimeError('ZIP layout/CRC failure')
            if (bundle.getinfo('setup.sh').external_attr>>16)&0o111!=0o111:
                raise RuntimeError('setup.sh is not executable')
            for name,expected in hashes.items():
                with bundle.open(name) as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=expected: raise RuntimeError('ZIP member hash failure')
            bundle.extractall(extracted)
        sys.path.insert(0,str(extracted)); previous=sys.modules.pop('cohere_decoding',None)
        spec=importlib.util.spec_from_file_location('cohere_lora_submission',extracted/'model.py')
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        if not Path(sys.modules['cohere_decoding'].__file__).resolve().is_relative_to(extracted):
            raise RuntimeError('Helper did not come from extracted ZIP')
        wrapped=module.Model(); checks=[]
        if next(wrapped.model.parameters()).dtype!=torch.bfloat16: raise RuntimeError('Wrong submission precision')
        processor=AutoProcessor.from_pretrained(str(checkpoint),local_files_only=True)
        for row in worker.official.manifest_rows(2)+worker.official.manifest_rows(-1):
            text=wrapped.predict(row['audio_filepath'])
            audio=worker.official.read_audio({'id':row['id'],'path':row['audio_filepath'],'duration':float(row['duration'])})
            inputs=processor([audio],sampling_rate=16000,language='en',punctuation=True,return_tensors='pt')
            chunks=inputs.pop('audio_chunk_index'); prompt=inputs['decoder_input_ids'].shape[1]; parts=[]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for index in range(len(chunks)):
                    chunk=worker.to_gpu({k:v[index:index+1] for k,v in inputs.items()})
                    output=wrapped.model.generate(**chunk,do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True)
                    if not (output[0,prompt:]==wrapped.model.config.eos_token_id).any():
                        output=wrapped.model.generate(**chunk,do_sample=False,num_beams=1,max_new_tokens=1000,use_cache=True)
                    parts.append(processor.tokenizer.decode(output[0],skip_special_tokens=True))
            if not isinstance(text,str) or text!=reassemble_english(parts,chunks)[0]:
                raise RuntimeError('Extracted ZIP wrapper differs from native single-chunk execution')
            checks.append({'id':row['id'],'duration':float(row['duration']),'native_single_chunk_parity':True})
        sys.path.remove(str(extracted))
        if previous is not None: sys.modules['cohere_decoding']=previous
    pending.replace(archive)
    report={'state':'verified','archive':str(archive),'bytes':archive.stat().st_size,
            'archive_sha256':worker.sha256(archive),'member_sha256':hashes,'actual_extracted_zip_checks':checks,
            'gpu':torch.cuda.get_device_name(),'official_dev':metrics}
    worker.write_json(out/'report.json',report); commit(); return report
