"""Losslessly DEFLATE verified submission ZIPs, preserving every member byte."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def compress(source,level=1):
    source=Path(source).resolve()
    receipt_path=source.with_suffix('.report.json')
    original=json.loads(receipt_path.read_text())
    if original['state']!='verified' or not original['local_wrapper_exact_parity']:
        raise ValueError('Source must have passed archive and wrapper verification')
    if sha(source)!=original['archive_sha256']:
        raise ValueError('Source archive does not match its verification receipt')
    destination=source.with_name(source.stem+'_lossless.zip')
    report_path=destination.with_suffix('.report.json')
    if destination.exists():
        if report_path.exists():
            report=json.loads(report_path.read_text())
            if (report['member_sha256']==original['member_sha256'] and
                    report['source_archive_sha256']==original['archive_sha256'] and
                    sha(destination)==report['archive_sha256']):
                return report
        raise FileExistsError('Preserve the existing destination before rebuilding')
    if shutil.disk_usage(destination.parent).free<source.stat().st_size+2*1024**3:
        raise RuntimeError('Insufficient free-space reserve')
    started=time.perf_counter()
    pending=destination.with_suffix('.zip.next')
    hashes=original['member_sha256']
    print(json.dumps({'event':'compression_started','source':str(source),'level':level}),flush=True)
    with zipfile.ZipFile(source) as src,zipfile.ZipFile(pending,'w',allowZip64=True) as dst:
        names=src.namelist()
        if len(names)!=len(set(names)) or set(names)!=set(hashes):
            raise ValueError('Source members differ from the verification receipt')
        for entry in src.infolist():
            info=copy.copy(entry)
            info.compress_type=zipfile.ZIP_DEFLATED
            info._compresslevel=level
            digest=hashlib.sha256()
            with src.open(entry) as reader,dst.open(info,'w',force_zip64=True) as writer:
                while block:=reader.read(1024**2):
                    digest.update(block);writer.write(block)
            if digest.hexdigest()!=hashes[entry.filename]:
                raise ValueError('Source member changed: '+entry.filename)
            print(json.dumps({'event':'member_compressed','source':source.name,
                              'member':entry.filename,'bytes':entry.file_size}),flush=True)
    # Read every decompressed byte, checking the ZIP CRC and independently
    # verifying SHA256 against the already GPU-tested original package.
    with zipfile.ZipFile(pending) as packed,zipfile.ZipFile(source) as src:
        if len(packed.namelist())!=len(hashes) or set(packed.namelist())!=set(hashes):
            raise ValueError('Compressed archive member list differs')
        for name,expected in hashes.items():
            if packed.getinfo(name).external_attr!=src.getinfo(name).external_attr:
                raise ValueError('Archive file permissions changed: '+name)
            with packed.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
                    raise ValueError('Decompressed member changed: '+name)
    pending.replace(destination)
    report={**original,'archive':str(destination),'archive_sha256':sha(destination),
        'bytes':destination.stat().st_size,'source_archive':str(source),
        'source_archive_sha256':original['archive_sha256'],
        'source_bytes':source.stat().st_size,'compression':'ZIP_DEFLATED',
        'compression_level':level,'all_decompressed_members_byte_identical':True,
        'wrapper_validation_basis':'Same SHA256 for every member as the original GPU-tested wrapper; no inference code, configuration, or weights changed',
        'verification':'Every decompressed member read to EOF (ZIP CRC) and independently SHA256-matched to original verified package; permissions preserved',
        'quantization_applied':False,'elapsed_seconds':time.perf_counter()-started}
    report['reduction_percent']=100*(1-report['bytes']/report['source_bytes'])
    pending_report=report_path.with_suffix('.json.next')
    pending_report.write_text(json.dumps(report,indent=2)+'\n');pending_report.replace(report_path)
    print(json.dumps({k:report[k] for k in ('archive','bytes','archive_sha256','reduction_percent','elapsed_seconds')},indent=2),flush=True)
    return report


def run(task):
    return compress(*task)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',nargs='+',type=Path)
    parser.add_argument('--level',type=int,choices=range(1,10),default=1)
    parser.add_argument('--workers',type=int,choices=[1,2],default=1)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports=list(pool.map(run,[(p,args.level) for p in args.archives]))
    print(json.dumps({'state':'lossless_packages_verified','archives':[r['archive'] for r in reports]}),flush=True)
