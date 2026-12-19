"""Single-process foreground training. Without --execute, only check inputs."""
import argparse, fcntl, json, os
from a3_teacher.train_contract import R,P,M,T,MANIFEST,OPTIONS,inputs,write,read

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',action='store_true',help='restore the complete midpoint checkpoint')
    args=parser.parse_args()
    m,contract=inputs()
    from a3_teacher.course_train import run_training,_validate_manifest
    _validate_manifest(m)
    print(json.dumps(contract),flush=True)
    if not args.execute:
        return
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(including_emulation=False)
    with (R/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=R/('train_resume' if args.resume else 'train')
        if out.exists() or (R/'training_verified.json').exists():
            raise FileExistsError(out)
        model=P
        start=0
        if args.resume:
            from verify_training import verify
            assert read(R/'train_contract.json')==contract
            assert not (R/'train/checkpoints'/f'{T:06d}'/'checkpoint_complete.json').exists()
            verify(midpoint_only=True)
            model=R/'train/checkpoints'/f'{M:06d}'/'pretrained_model'
            start=M
        else:
            write(R/'train_contract.json',contract)
            write(R/'train_manifest.json',m)
        receipt=run_training(MANIFEST,parent_checkpoint=model,model=model,output_dir=out,
                             steps=T-start,resume_step=start,job_record=contract,**OPTIONS)
        assert receipt['status']=='complete'
        print(json.dumps(receipt),flush=True)

if __name__=='__main__':
    main()
