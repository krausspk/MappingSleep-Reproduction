"""One-time signature migration for the explicit EPCTL06 C1- label alias."""
import json
import msvcrt
import anphy_c1_batch as b

old_hash = b.sha(b.ROOT/'anphy_c1_batch_before_C1_label_fix.py')
new_hash = b.sha(b.ROOT/'anphy_c1_batch.py')
if old_hash != '14eeec8fa44ed46d6f966aabf43f2b1a5a38bd37d112cd5c26214aab9deacb2d':
    raise RuntimeError('Unexpected previous processing version')
with (b.ROOT/'batch.lock').open('r+b') as lock:
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    changed = []
    for folder in sorted(b.RESULT.iterdir()):
        if not folder.is_dir():
            continue
        for filename in ('checkpoint.json','complete.json'):
            path = folder/filename
            if not path.exists():
                continue
            original = json.loads(path.read_text(encoding='utf-8'))
            recipe = original['signature']['recipe']
            if recipe['code_sha256'] == new_hash:
                continue
            if recipe['code_sha256'] != old_hash:
                raise RuntimeError('Unexpected checkpoint version: '+str(path))
            if recipe['config'] != {p.name:b.sha(p) for p in sorted(b.CONFIG.iterdir()) if p.is_file()}:
                raise RuntimeError('Configuration changed: '+str(path))
            backup = path.with_name(path.name+'.before_C1_label_fix')
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
            recipe['code_sha256'] = new_hash
            b.save_json(path, original)
            changed.append(str(path))
    b.save_json(b.ROOT/'C1_label_fix_migration.json', dict(old_code_sha256=old_hash,new_code_sha256=new_hash,
               changed_manifests=changed, note='Only explicit C1- to nominal C1 channel-name mapping and error message changed. Original label retained in metadata; electrical reference unspecified. EEG processing, model and computed channel files untouched; previous signatures backed up.'))
    print('Pruefmanifeste aktualisiert:',len(changed),'; keine Kanaldatei veraendert.')
