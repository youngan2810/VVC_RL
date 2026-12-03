"""I/O fixtures only. No native encode, dataset scan or Agent training."""
import importlib.util
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from vvcrl import d51_io as io


def fixture(root):
    episode=root/'episodes/example';episode.mkdir(parents=True)
    (episode/'stream.266').write_bytes(b'fixture-stream'*10000)
    (episode/'result.json').write_text('{"fixture":true}')
    io.write_json(episode/'SEAL.json',{n:io.sha(episode/n) for n in ('stream.266','result.json')})
    (root/'checkpoints').mkdir()
    (root/'checkpoints/state_fixture.pt').write_bytes(b'checkpoint-fixture')
    io.write_json(root/'ENCODES.json',[{'key':'a','status':'reserved-before-native-launch'}])
    io.write_json(root/'RUN_BINDING.json',{'fixture':True})
    return episode


class IOTests(unittest.TestCase):
    def setUp(self):io._VERIFIED.clear();io._STORES.clear()

    def test_lazy_full_verification_once_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';episode=fixture(root);calls=[]
            def verify(folder):
                calls.append(folder)
                for name,h in json.loads((folder/'SEAL.json').read_text()).items():
                    if io.sha(folder/name)!=h:raise ValueError('integrity')
                return {'folder':str(folder),'result':{'fixture':True}}
            first=io.verified_once('fixture',episode,verify,stage_root=Path(temp)/'cache')
            second=io.verified_once('fixture',episode,verify,stage_root=Path(temp)/'cache')
            self.assertEqual(first,second);self.assertEqual(len(calls),1)
            p=Path(first['folder'])/'result.json';p.chmod(0o644);p.write_text('changed')
            with self.assertRaises(ValueError):io.verified_once('fixture',episode,verify)

    def test_corruption_rejected_before_first_use(self):
        with tempfile.TemporaryDirectory() as temp:
            episode=fixture(Path(temp)/'run');(episode/'stream.266').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                io.verified_once('bad',episode,lambda p:None,stage_root=Path(temp)/'cache')

    def test_delta_exports_do_not_recompress_old_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';fixture(root);store=io.recovery_store(root)
            store.save();first=store.compressed_bytes
            store.save();self.assertEqual(first,store.compressed_bytes)
            io.write_json(root/'ENCODES.json',[{'key':'a','status':'sealed'}])
            store.save();self.assertEqual(store.compressed_bytes-first,(root/'ENCODES.json').stat().st_size)
            self.assertEqual(store.index['sealed']['episodes/example']['files'],3)

    def test_recovery_round_trip_includes_reserved_ledger_and_reuses_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);root=temp/'run';fixture(root)
            archive=io.pack_recovery(root,temp/'recovery.zip')
            restored=temp/'restored';io.restore_recovery(archive,restored)
            self.assertEqual(json.loads((restored/'ENCODES.json').read_text())[0]['status'],'reserved-before-native-launch')
            for p in root.rglob('*'):
                if p.is_file():self.assertEqual(p.read_bytes(),(restored/p.relative_to(root)).read_bytes())
            store=io.recovery_store(restored)
            with patch.object(store,'object',wraps=store.object) as make:
                store.save()
                self.assertFalse(any(any(n.startswith('episodes/') for n in call.args[0]) for call in make.call_args_list))

    def test_corrupt_recovery_object_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);root=temp/'run';fixture(root);folder=io.recovery_store(root).save()
            next((folder/'objects').glob('*.zip')).write_bytes(b'bad-object')
            with self.assertRaises(ValueError):io.restore_recovery(folder,temp/'restored')

    def test_inventory_never_calls_full_verifier(self):
        from types import SimpleNamespace
        from vvcrl.config import Profile,TRAINING_REWARD_PROTOCOL
        from dataclasses import asdict
        info={'identity':{'encoder_sha256':'encoder','profile':asdict(Profile())},
              'training_ap':{'protocol':TRAINING_REWARD_PROTOCOL}}
        refs=SimpleNamespace(entries=[dict(method='qpa',split='train',video='v',rate=50,result=info)])
        module=SimpleNamespace(load_frozen_d4=lambda *a:(None,{'50':1.}),
            load_toolchain=lambda *a:{},source_binding=lambda *a:{},ROOT='root',
            References=lambda *a:refs,Donors=lambda *a:SimpleNamespace(entries=[],binding=[]),
            locked_plan=lambda:{'schedule':[{'video':'v','rate':50}],'validation':[]},
            model_hash=lambda *a:'model',asdict=asdict,SCHEMA='fixture')
        cfg=dict(d4_checkpoint='cp',d4_checkpoint_sha256='hash',toolchain='native',source_manifest='manifest',
                 source_bundle='bundle',source_bundle_sha256='hash',reference_roots=[],donor_roots=[],max_new_encodes=128)
        with patch('torch.load',return_value={'binding':{'binary_sha256':{'encoder':'encoder','decoder':'decoder'}}}),\
             patch('vvcrl.d51_run._verified_result',side_effect=AssertionError('full verifier forbidden')):
            report=io.fast_inventory(cfg,module,None)
        self.assertEqual(len(report['cache_metadata_candidates']),1)
        self.assertIn('METADATA ONLY',report['cache_status'])

    def test_overlay_does_not_change_method_or_learner(self):
        # Isolated module object avoids installing the patch into this test process.
        from vvcrl.d51 import method_contract,OptionPolicy
        before=method_contract();p=OptionPolicy();weights={k:v.clone() for k,v in p.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';fixture(root);io.recovery_store(root).save()
        self.assertEqual(before,method_contract())
        for k,v in p.state_dict().items():self.assertTrue(v.equal(weights[k]))

    def test_applied_overlay_shares_verification_between_reference_instances(self):
        script=r'''
import json,tempfile
from pathlib import Path
from unittest.mock import patch
import vvcrl.d51_run as run
from vvcrl.d51 import method_contract
from vvcrl import d51_io as io
before=method_contract();calls=[]
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);ep=root/'episodes'/'one';ep.mkdir(parents=True)
    gt={'protocol':{'fixture':True},'gt_sha256':'g','ground_truth':[{'video_id':'v'}]}
    result={'split':'train','rate':50,'identity':{'fixture':True},'training_ap':gt,
            'model_sha256':None,'deterministic':True,'requested_action_distribution':{'0':1.}}
    (ep/'result.json').write_text(json.dumps(result));(ep/'frames.json').write_text('[]')
    io.write_json(ep/'SEAL.json',{n:io.sha(ep/n) for n in ('result.json','frames.json')})
    io.write_json(root/'TRAIN_BINDING.json',{'binary_sha256':{'decoder':'decoder'}})
    io.write_json(root/'D5_CACHE_INVENTORY.json',{'verified':[{'folder':'episodes/one'}]})
    def verifier(folder):
        calls.append(str(folder))
        for name,h in json.loads((folder/'SEAL.json').read_text()).items():assert io.sha(folder/name)==h
        return json.loads((folder/'result.json').read_text())
    with patch.object(run,'_verified_result',side_effect=verifier):
        io.apply()
        a=run.References([root],'frozen',{'decoder':'decoder'})
        b=run.References([root],'frozen',{'decoder':'decoder'})
        params=('qpa','v',50,'train',result['identity'],{'protocol':gt['protocol'],'gt_sha256':'g','frames':gt['ground_truth']},1.)
        assert a.find(*params) is not None
        assert b.find(*params) is not None
        assert len(calls)==1
assert before==method_contract()
print('SESSION_CACHE_SHARED_PASS')
'''
        out=subprocess.run([sys.executable,'-c',script],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True)
        self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertIn('SESSION_CACHE_SHARED_PASS',out.stdout)


if __name__=='__main__':unittest.main()
