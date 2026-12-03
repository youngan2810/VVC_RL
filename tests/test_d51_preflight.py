"""Preflight packaging/orchestration tests; no native process or Agent training."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from vvcrl import d51_preflight as pref


class PreflightTests(unittest.TestCase):
    def test_partial_native_evidence_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):pref.validate_native(temp,{},'checkpoint')

    def test_failure_always_exports_summary_log_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);archive=root/'D51_PREFLIGHT_RESULTS.zip'
            with patch('vvcrl.d51_run.inventory',side_effect=ValueError('fixture metadata failure')),\
                 patch('subprocess.Popen',side_effect=AssertionError('native must not start')):
                with self.assertRaisesRegex(RuntimeError,'download'):
                    pref.execute({},None,runs_root=root/'runs',destination=archive,reuse_native='')
            with zipfile.ZipFile(archive) as z:
                summary=json.loads(z.read('D51_PREFLIGHT_SUMMARY.json'))
                self.assertEqual(summary['status'],'FAIL');self.assertEqual(summary['failed_stage'],'metadata')
                self.assertFalse(summary['training_performed']);self.assertFalse(summary['test30_performed'])
                self.assertIn('fixture metadata failure',z.read('ERROR.log').decode())
                manifest=json.loads(z.read('PREFLIGHT_MANIFEST.json'))
                for name,h in manifest['files'].items():
                    import hashlib
                    self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),h)

    def test_package_retains_evidence_and_excludes_raw_yuv(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';root.mkdir();(root/'recon').mkdir()
            (root/'recon/0.yuv').write_bytes(b'raw');(root/'source.yuv').write_bytes(b'raw')
            (root/'stream.266').write_bytes(b'fixture-stream');(root/'ERROR.log').write_text('fixture')
            archive=pref.package_results(root,Path(temp)/'results.zip')
            with zipfile.ZipFile(archive) as z:
                self.assertIn('stream.266',z.namelist());self.assertIn('ERROR.log',z.namelist())
                self.assertFalse(any(n.endswith('.yuv') for n in z.namelist()))

    def test_notebook_preflight_only_reuse_and_single_output(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('pref_builder',root/'scripts/make_d51_preflight_notebook.py')
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        path=builder.build(root);n=json.loads(path.read_text())
        self.assertEqual(len(n['cells']),4)
        for c in n['cells'][1:]:compile(c['source'],'preflight notebook','exec')
        env={};exec(n['cells'][1]['source'],env)
        self.assertTrue(env['RUN_NATIVE_SMOKE'])
        self.assertFalse(any(env[k] for k in ('RUN_TRAINING','RUN_VALIDATION','RUN_UNCONDITIONAL','RUN_TEST30')))
        self.assertEqual(env['PREFLIGHT_ZIP'],'/kaggle/working/D51_PREFLIGHT_RESULTS.zip')
        self.assertIn('REUSED_PREPARED_SESSION',n['cells'][2]['source'])
        self.assertIn('finally:',n['cells'][3]['source'])


if __name__=='__main__':unittest.main()
