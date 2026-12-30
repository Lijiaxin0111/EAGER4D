"""Portable input checks only. No surrogate reconstruction, feedback or search."""
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from eager4d.backbone.tool.common import ProtocolError, write_json
from eager4d.videos import dataset
from eager4d.videos.__main__ import remote_command


def clip(path, offset):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 120))
    try:
        assert writer.isOpened()
        for i in range(16):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.circle(frame, (30 + i * 5, 60 + offset), 14, (10, 50, 220), -1)
            writer.write(frame)
    finally:
        writer.release()


class VideoTests(unittest.TestCase):
    def test_order_and_duplicate_checks(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ProtocolError, 'No MP4'):
                dataset.inspect(root)
            clip(root / '02.mp4', 1)
            clip(root / '01.MP4', 0)
            items = dataset.inspect(root)['videos']
            self.assertEqual([t['file'] for t in items], ['01.MP4', '02.mp4'])
            self.assertEqual([t['frames'] for t in items], [16, 16])
            (root / 'duplicate.mp4').write_bytes((root / '02.mp4').read_bytes())
            with self.assertRaisesRegex(ProtocolError, 'Duplicate'):
                dataset.inspect(root)

    def test_source_groups_of_different_cuts_cannot_cross_splits(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            clip(root / 'first.mp4', 1)
            write_json(root / 'sources.json', {'first.mp4': 'same_recording'})
            train = dataset.index(root, 'train', dataset.RAW)
            clip(root / 'first.mp4', 2)
            test = dataset.index(root, 'test', dataset.RAW)
            with self.assertRaisesRegex(ProtocolError, 'crosses train/test'):
                dataset.validate(test, 'test', dataset.RAW, train)

    def test_remote_is_only_an_argument_preserving_native_cli(self):
        args = ['prepare', 'case', '--videos', 'quoted space;literal']
        command = remote_command('user@worker', '/work/Omni4D', args)
        self.assertEqual(shlex.split(command[-1]), ['cd', '/work/Omni4D', '&&',
                                                   '.venv/bin/python', '-m', 'eager4d', *args])
        for host in ('-option', 'host name', 'user@host;argument'):
            with self.assertRaises(ValueError):
                remote_command(host, '/work/Omni4D', args)
        with self.assertRaises(ValueError):
            remote_command('worker', '/work/Omni4D', ['shell'])
