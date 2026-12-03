"""One-time migration for the label newline fix; never changes computed arrays."""
import json
import msvcrt
import anphy_c1_batch as b

old_hash = b.sha(b.ROOT/'anphy_c1_batch_before_newline_fix.py')
new_hash = b.sha(b.ROOT/'anphy_c1_batch.py')
if old_hash != '7f8f66fcbf684e6fb63e81935a39d69e2820939561dd9ad5c5f32d97d17468d6':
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
            backup = path.with_name(path.name+'.before_newline_fix')
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
            recipe['code_sha256'] = new_hash
            b.save_json(path, original)
            changed.append(str(path))
    b.save_json(b.ROOT/'newline_fix_migration.json', dict(old_code_sha256=old_hash,new_code_sha256=new_hash,
               changed_manifests=changed, note='Only universal-newline reading of stage labels changed. EEG processing, model and computed channel files untouched; previous signatures backed up.'))
    print('Pruefmanifeste aktualisiert:',len(changed),'; keine Kanaldatei veraendert.')
