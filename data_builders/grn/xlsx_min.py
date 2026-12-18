import zipfile, re
import xml.etree.ElementTree as ET
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def _col(ref):
    s = re.match(r'([A-Z]+)', ref).group(1); n = 0
    for ch in s: n = n * 26 + ord(ch) - 64
    return n - 1
def read_xlsx(path, sheet=1):
    """Minimal xlsx reader (no openpyxl): returns list of rows (lists of str)."""
    z = zipfile.ZipFile(path)
    ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS):
            ss.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['m'])))
    root = ET.fromstring(z.read('xl/worksheets/sheet%d.xml' % sheet))
    rows = []
    for r in root.iter('{%s}row' % NS['m']):
        row = {}
        for c in r.findall('m:c', NS):
            v = c.find('m:v', NS); t = c.get('t')
            if t == 'inlineStr':
                val = ''.join(x.text or '' for x in c.iter('{%s}t' % NS['m']))
            elif v is None: val = ''
            elif t == 's': val = ss[int(v.text)]
            else: val = v.text
            row[_col(c.get('r'))] = val
        rows.append([row.get(i, '') for i in range(max(row) + 1)] if row else [])
    return rows
