"""Launcher tests use orchestration fixtures, never real training or encoding."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from vvcrl import d51_launch as launch


class LauncherTests(unittest.TestCase):
    def test_requires_explicit_authorization(self):
        with self.assertRaises(PermissionError):launch.execute({},None,{})

    def test_order_and_complete_safe_export_without_test_stage(self):
        events=[]
        class FixtureRun:
            def __init__(self,cfg,resume=False):
                self.output=Path(cfg['output']);self.output.mkdir()
                self.progress={'updates':0,'trained':False}
                launch.save(self.output/'RUN_BINDING.json',{'fixture':True})
            def train(self):
                events.append('train');self.progress.update(updates=4,trained=True)
            def evaluate(self):
                assert self.progress['trained'];events.append('validate')
                for u in range(1,5):launch.save(self.output/'validations'/f'update_{u}.json',{'fixture':True})
                launch.save(self.output/'VALIDATION.json',{'comparisons':{'fixture':True},
                    'methods':{'d51':{'all_caps_pass':True}},'eligible_for_unconditional':False})
                return {'selected_update':1,'candidates':[]}
            def close(self):events.append('close')
            def save(self):raise AssertionError('launcher must not force-save weights')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);output=root/'run';archive=root/'results.zip'
            layer=SimpleNamespace(pack_recovery=lambda *a:events.append('recovery'),
                                  final_export=lambda p,d:launch.error_export(p,d))
            with patch('vvcrl.d51_run.Run',FixtureRun),\
                 patch.object(launch,'readiness',return_value={'fixture':True}),\
                 patch('vvcrl.engine.NativeProcess',side_effect=AssertionError('no real native')):
                launch.execute({'output':str(output)},layer,{},authorize_training=True,authorize_validation=True,destination=archive)
            self.assertEqual(events,['train','validate','close','recovery'])
            with zipfile.ZipFile(archive) as outer:
                self.assertEqual(set(outer.namelist()),{'VVC_RL_payload.bin','payload_sha256.txt'})
                import io
                with zipfile.ZipFile(io.BytesIO(outer.read('VVC_RL_payload.bin'))) as z:
                    summary=json.loads(z.read('D51_TRAINVAL_SUMMARY.json'))
                    self.assertEqual(summary['training_updates_completed'],4)
                    self.assertEqual(summary['validation_checkpoints_completed'],4)
                    self.assertEqual(summary['selected_update'],1)
                    self.assertFalse(summary['test30_performed'])

    def test_failed_update_does_not_overwrite_checkpoint(self):
        events=[]
        class FailedRun:
            def __init__(self,cfg,resume=False):
                self.output=Path(cfg['output']);self.output.mkdir();self.progress={'updates':0,'trained':False}
                (self.output/'checkpoint.fixture').write_bytes(b'last coherent checkpoint')
            def train(self):raise ValueError('fixture partial update interruption')
            def evaluate(self):raise AssertionError('Validation must not start')
            def close(self):events.append('close')
            def save(self):raise AssertionError('Do not save partial in-memory update')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);output=root/'run';archive=root/'results.zip'
            layer=SimpleNamespace(pack_recovery=lambda *a:None,final_export=lambda p,d:launch.error_export(p,d))
            with patch('vvcrl.d51_run.Run',FailedRun),patch.object(launch,'readiness',return_value={}):
                with self.assertRaisesRegex(RuntimeError,'Run stopped'):
                    launch.execute({'output':str(output)},layer,{},authorize_training=True,authorize_validation=True,destination=archive)
            self.assertTrue(archive.is_file());self.assertEqual((output/'checkpoint.fixture').read_bytes(),b'last coherent checkpoint')
            self.assertEqual(events,['close'])

    def test_notebook_pins_review_and_stages(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('trainval_builder',root/'scripts/make_d51_trainval_notebook.py')
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        notebook=json.loads(builder.build(root).read_text())
        for c in notebook['cells'][1:]:compile(c['source'],'TrainVal cell','exec')
        env={};exec(notebook['cells'][1]['source'],env)
        self.assertTrue(env['RUN_TRAINING']);self.assertTrue(env['RUN_VALIDATION'])
        self.assertFalse(env['RUN_NATIVE_SMOKE']);self.assertFalse(env['RUN_TEST30']);self.assertFalse(env['RUN_UNCONDITIONAL'])
        self.assertIn('REVIEWED_PREFLIGHT=',notebook['cells'][2]['source'])
        self.assertNotIn('preflight_runner.execute(',notebook['cells'][2]['source'])
        self.assertIn('launcher.execute(',notebook['cells'][3]['source'])


if __name__=='__main__':unittest.main()
