"""校对导入不得覆盖原始冻结数据，也不能把划掉的空答案算进 CER。"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location('apply_review', Path(__file__).resolve().parents[1] / 'scripts/apply_formula_review.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_user_review_preserves_original_and_excludes_unscorable(tmp_path, monkeypatch):
    (tmp_path / 'references').mkdir()
    image = tmp_path / 'sample.png'
    image.write_bytes(b'image')
    original = {'version': 'v1', 'frozen': True, 'items': [
        {'id': 'crossed', 'image': 'sample.png', 'sha256': hashlib.sha256(b'image').hexdigest(), 'gold': 'x=1', 'status': 'verified'},
        {'id': 'kept', 'image': 'sample.png', 'sha256': hashlib.sha256(b'image').hexdigest(), 'gold': 'x=1', 'status': 'verified'},
    ]}
    original_path = tmp_path / 'references/formula_testset.json'
    original_path.write_text(json.dumps(original))
    (tmp_path / 'references/formula_diagnostic_crops.json').write_text(json.dumps([{'key':'d1','gold':'a=1'}]))
    testset = tmp_path / 'export.json'
    testset.write_text(json.dumps([{'id':'crossed','gold':'','status':'corrected','note':'写了但是又划掉的视作没写'}, {'id':'kept','gold':'x=2\\\n','status':'corrected','note':''}]))
    diagnostic = tmp_path / 'diag.json'
    diagnostic.write_text(json.dumps([{'id':'d1','gold':'a=2','status':'corrected','note':'修正'}]))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['apply_formula_review', '--testset', str(testset), '--diagnostic', str(diagnostic)])
    module.main()
    updated = json.loads((tmp_path / 'references/formula_testset_user_reviewed.json').read_text())
    assert json.loads(original_path.read_text()) == original
    assert updated['items'][0]['gold'] == '' and not updated['items'][0]['score_included']
    assert updated['items'][1]['gold'] == 'x=2' and updated['items'][1]['score_included']
    assert not updated['frozen']
    assert json.loads((tmp_path / 'references/formula_diagnostic_user_reviewed.json').read_text())[0]['gold'] == 'a=2'
