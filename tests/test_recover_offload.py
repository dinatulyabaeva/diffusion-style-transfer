"""Recovery preserves existing pixels and original provenance across interruptions."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.common import read_json, sha256, write_json
from stage2 import recover_offload as recovery

SOURCE = Path(__file__).resolve().parents[1]


class OffloadRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.previous = Path.cwd()
        self.temporary = tempfile.TemporaryDirectory()
        os.chdir(self.temporary.name)

    def tearDown(self):
        os.chdir(self.previous)
        self.temporary.cleanup()

    def create_run(self, name='control_only', method='control_only', count=15):
        output = Path('outputs/stage2') / name
        output.mkdir(parents=True)
        run = dict(config={'method': method, 'experiment': f'stage2/{name}'},
                   manifest_sha256='manifest', style_reference_sha256='reference',
                   model_revisions={'model': 'commit'}, environment={'platform': 'kernel', 'gpu': 'T4'},
                   all_noise_hash='noise', implementation_sha256={'run_baseline.py': recovery.OLD_RUNNER,
                                                                'common.py': recovery.COMMON})
        if method == 'lora':
            run['lora_files'] = {'adapter.safetensors': 'trained-weights'}
        run['fingerprint'] = recovery.fingerprint(run)
        write_json(output / 'run.json', run)
        for number in range(count):
            image = output / f'{number:012d}_s42.png'
            image.write_bytes(f'original pixels {name} {number}'.encode())
            write_json(image.with_suffix('.json'), dict(fingerprint=run['fingerprint'],
                       output_path=str(image), image_sha256=sha256(image), seconds=22.0))
        return output, run

    def test_completed_sixty_images_keep_pixels_and_original_provenance(self):
        for name, method in [('control_only', 'control_only'), ('ip_const_0.3', 'ip_adapter'),
                             ('ip_const_0.6', 'ip_adapter'), ('ip_const_0.9', 'ip_adapter')]:
            output, run = self.create_run(name, method)
            pixels = {p.name: p.read_bytes() for p in output.glob('*.png')}
            original_metadata = {p.name: p.read_bytes() for p in output.glob('*.json')}
            self.assertEqual(recovery.migrate(output), 15)
            new = read_json(output / 'run.json')
            self.assertNotEqual(new['fingerprint'], run['fingerprint'])
            self.assertEqual(new['fingerprint'], recovery.fingerprint(new))
            self.assertEqual(new['implementation_sha256']['run_baseline.py'], recovery.NEW_RUNNER)
            for path in output.glob('*_s*.json'):
                value = read_json(path)
                self.assertEqual(value['fingerprint'], new['fingerprint'])
                self.assertEqual(value['generation_provenance']['fingerprint'], run['fingerprint'])
                self.assertEqual(value['generation_provenance']['implementation_sha256'], run['implementation_sha256'])
            for filename, original in original_metadata.items():
                self.assertEqual((recovery.BACKUP / name / filename).read_bytes(), original)
            self.assertEqual(pixels, {p.name: p.read_bytes() for p in output.glob('*.png')})
            # Later test images belong to the same corrected run and survive repeat recovery.
            (output / 'later_test.png').write_bytes(b'later-generation')
            self.assertEqual(recovery.migrate(output), 0)
            self.assertTrue((output / 'later_test.png').exists())

    def test_empty_failed_lora_run_can_resume(self):
        output, original = self.create_run('lora_r4_const_0.5', 'lora', 0)
        self.assertEqual(recovery.migrate(output), 0)
        self.assertEqual(read_json(output / 'run.json')['lora_files'], original['lora_files'])
        self.assertTrue((recovery.BACKUP / output.name / 'complete.json').exists())

    def test_interrupted_metadata_updates_resume_from_original_snapshot(self):
        output, original = self.create_run(count=3)
        actual_write = recovery.write_json
        def interrupted(path, value):
            if Path(path) == output / '000000000001_s42.json':
                raise OSError('simulated interruption')
            return actual_write(path, value)
        with patch.object(recovery, 'write_json', side_effect=interrupted):
            with self.assertRaises(OSError):
                recovery.migrate(output)
        self.assertEqual(read_json(output / 'run.json')['fingerprint'], original['fingerprint'])
        self.assertNotEqual(read_json(output / '000000000000_s42.json')['fingerprint'], original['fingerprint'])
        self.assertEqual(recovery.migrate(output), 3)
        final = read_json(output / 'run.json')['fingerprint']
        self.assertTrue(all(read_json(p)['fingerprint'] == final for p in output.glob('*_s*.json')))

    def test_unrecognized_source_hash_and_modified_pixels_are_rejected(self):
        output, original = self.create_run()
        altered = deepcopy(original)
        altered['implementation_sha256']['run_baseline.py'] = 'another-runner'
        altered['fingerprint'] = recovery.fingerprint(altered)
        write_json(output / 'run.json', altered)
        with self.assertRaises(ValueError):
            recovery.migrate(output)
        write_json(output / 'run.json', original)
        (output / '000000000000_s42.png').write_bytes(b'modified')
        with self.assertRaises(ValueError):
            recovery.migrate(output)
        self.assertFalse((recovery.BACKUP / output.name / 'manifest.json').exists())

    def test_existing_lora_images_are_not_relabelled(self):
        output, _ = self.create_run('lora_r4_const_0.5', 'lora', 1)
        with self.assertRaises(ValueError):
            recovery.migrate(output)

    def test_runner_validation_accepts_only_the_published_correction(self):
        Path('src').mkdir()
        for name in ['run_baseline.py', 'common.py']:
            (Path('src') / name).write_bytes((SOURCE / 'src' / name).read_bytes())
        recovery.verify_code()
        self.assertEqual(sha256(recovery.BACKUP / 'original_run_baseline.py'), recovery.OLD_RUNNER)
        path = Path('src/run_baseline.py')
        path.write_text(path.read_text() + '\n# Unrelated change\n')
        with self.assertRaises(ValueError):
            recovery.verify_code()


if __name__ == '__main__':
    unittest.main()
