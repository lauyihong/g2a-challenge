"""Append one explicitly named Task3 progress note to the server progress log."""
import pathlib,sys
R=pathlib.Path(__file__).resolve().parent
p=R/sys.argv[1]
assert p.parent==R and p.name.startswith('task3_progress_') and p.suffix=='.md'
text=p.read_text(encoding='utf-8-sig')
with (R.parent/'PROGRESS.md').open('a',encoding='utf-8') as f:f.write(text)
print('Appended',p.name)
