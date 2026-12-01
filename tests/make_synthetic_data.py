"""Generate small artificial audio for integration checks; never scientific evidence."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf


def create(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    (root/'train_audio').mkdir(exist_ok=True);(root/'train_soundscapes').mkdir(exist_ok=True)
    codes=['b0','b1','b2','frog'];rng=np.random.default_rng(7)
    pd.DataFrame({'primary_label':codes,'class_name':['Aves']*3+['Amphibia'],
        'common_name':codes,'scientific_name':codes}).to_csv(root/'taxonomy.csv',index=False)
    pd.DataFrame(columns=['row_id']+codes).to_csv(root/'sample_submission.csv',index=False)
    rows=[]
    for c in codes:
        for i in range(12):
            fn=f'{c}_XC{i:03d}.ogg'
            sf.write(root/'train_audio'/fn,rng.normal(0,.05,160000),32000,format="WAV")
            rows.append(dict(filename=fn,primary_label=c,secondary_labels='[]',rating=4,latitude=-10,longitude=-50))
    pd.DataFrame(rows).to_csv(root/'train.csv',index=False)
    ann=[]
    for i in range(15):
        fn=f'BC2026_Train_{i:04d}_S{i+1:02d}_20220101_120000.ogg'
        sf.write(root/'train_soundscapes'/fn,rng.normal(0,.04,32000*60),32000,format="WAV")
        if i<12:
            for j in range(12):
                ann.append(dict(filename=fn,start=j*5,end=(j+1)*5,primary_label=codes[(i+j)%4]))
    pd.DataFrame(ann).to_csv(root/'train_soundscapes_labels.csv',index=False)


if __name__=='__main__':
    create('tmp/synthetic_data')
    for version in ['v1','v2','v3']:
        cfg=dict(pilot=False,workers=0,batch_size=8,n_boot=5,train_windows_per_file=1)
        if version=='v1':cfg.update(adapt_epochs=1,rounds=1,epochs_per_round=1,max_unlabeled_files=2)
        if version=='v2':cfg.update(base_epochs=1,ft_epochs=1,focal_replay_windows=16,noise_pool_files=2,noise_bank_size=10)
        if version=='v3':cfg.update(epochs=1,variants=['V0','SE','BGS','SLOT'],slot_dim=16,adapter_dim=8,kmeans_bg_windows=5,kmeans_windows_per_class=2)
        Path(f'tmp/{version}_smoke.json').write_text(json.dumps(cfg))
