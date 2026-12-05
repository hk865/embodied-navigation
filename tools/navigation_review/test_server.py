import json, threading, unittest, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from server import load_data, load_grid, DEFAULT, handler
import tempfile, shutil
from pathlib import Path

class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.assets = load_data(DEFAULT)
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(cls.data, cls.assets))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = 'http://127.0.0.1:%d' % cls.server.server_port
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close()
    def test_real_evidence(self):
        self.assertEqual(len(self.data['frames']), 10)
        self.assertEqual(len(self.assets), 40)
        for f in self.data['frames']:
            self.assertLessEqual(len(f['points']), 12000)
            self.assertFalse(f['provenance']['control_enabled'])
            self.assertFalse(f['provenance']['cross_projection_available'])
            self.assertTrue(f['trajectory'])
    def test_grid_integrity(self):
        for f in self.data['frames']:
            g = f['grid']
            self.assertTrue(g['sha256_verified'])
            self.assertEqual(g['resolution_m'], .05)
            self.assertEqual(len(g['cells']), g['metadata']['counts']['total'])
            self.assertEqual(sum(c[2] == 0 for c in g['cells']), g['metadata']['counts']['free'])
            self.assertEqual(sum(c[2] == 1 for c in g['cells']), g['metadata']['counts']['occupied'])
            self.assertEqual(g['metadata']['free_space_semantics']['free_mode'], 'floor')
    def test_corrupted_grid_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copy(DEFAULT/'s01/height_chart_000.json', path/'height_chart_000.json')
            (path/'height_chart_000.npz').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                load_grid(path)
    def test_http_data(self):
        with urllib.request.urlopen(self.url+'/api/data') as r:
            self.assertEqual(json.load(r)['mode'], 'historical-read-only')
    def test_real_images(self):
        for path in self.assets:
            with urllib.request.urlopen(self.url+path) as r:
                self.assertEqual(r.read(8), b'\x89PNG\r\n\x1a\n')
    def test_no_arbitrary_files(self):
        for path in ['/etc/passwd','/assets/../../etc/passwd','/api/goto']:
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(self.url+path)
            self.assertEqual(error.exception.code,404)
    def test_no_control(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(self.url+'/api/goto',data=b'{}'))
        self.assertEqual(error.exception.code,405)
if __name__ == '__main__': unittest.main()
