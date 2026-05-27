import re, sys

with open(r'c:\Users\19437\Desktop\sakura_classification\1毕业论文（设计）任务书.doc', 'rb') as f:
    data = f.read()

# Try UTF-16LE
text = data.decode('utf-16le', errors='ignore')
readable = ''.join(c for c in text if c.isprintable() or c in '\n\r\t')
# Filter to get meaningful Chinese content
lines = [l.strip() for l in readable.split('\n') if len(l.strip()) > 2]
for line in lines[:200]:
    print(line)
