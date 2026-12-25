"""Build a ProComm-style .docx (Full-Paper-template.docx styles/page layout) from a paper_*.tex source.
Usage: python make_docx.py TEMPLATE.docx PAPER.tex OUT.docx
Handles only the LaTeX subset used in paper_a/paper_b (sections, itemize, tables from \\input/tabular, figures, 2 equations, inline math, cite/ref)."""
import re, sys, os, zipfile, shutil, tempfile
from xml.sax.saxutils import escape
try: from PIL import Image
except ImportError: Image = None
tpl, texf, outpath = sys.argv[1:4]
base = os.path.dirname(os.path.abspath(texf))
src = open(texf, encoding="utf8").read()
src = re.sub(r"(?<!\\)%.*", "", src)
title = re.search(r"\\title\{(.*?)\}\n", src, flags=re.S).group(1).strip()
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, flags=re.S).group(1).strip()
keywords = re.search(r"\\begin\{IEEEkeywords\}\s*(.*?)\s*\\end\{IEEEkeywords\}", src, flags=re.S).group(1).strip()
if r"\begin{thebibliography}" not in src:   # BibTeX build: use the compiled .bbl (IEEEtran style) as the reference list
    bbl = open(os.path.splitext(os.path.abspath(texf))[0] + ".bbl", encoding="utf8").read()
    bbl = bbl[bbl.index(r"\bibitem"):]
    bbl = re.sub(r"\\BIBentry\w+", "", bbl); bbl = re.sub(r"\\newblock\s*", "", bbl); bbl = re.sub(r"\\url\{(.*?)\}", r"\1", bbl)
    bbl = re.sub(r"(\\bibitem\{[^}]*\})\s*\n", r"\1 ", bbl); bbl = re.sub(r"\\hskip[^\\]*\\relax", " ", bbl); bbl = bbl.replace("\\relax", ""); bbl = bbl.replace("~", " ")
    bbl = re.sub(r"(?<![A-Za-z])\{([^{}]*)\}", r"\1", bbl)
    src = src[:src.index(r"\bibliographystyle")] + "\\begin{thebibliography}{99}\n" + bbl
    src = src.replace(r"\FloatBarrier", "")
body = src[src.index(r"\section{Introduction}"):src.index(r"\begin{thebibliography}")]
bibtxt = src[src.index(r"\begin{thebibliography}"):]
bibs = re.findall(r"\\bibitem\{(.*?)\} (.*?)(?=\n\\bibitem|\n\\end\{thebibliography\})", bibtxt, flags=re.S)
cite_no = {k: i + 1 for i, (k, _) in enumerate(bibs)}

# ---------- label numbering (tables / figures in order of appearance)
labels = {}; tn = fn = 0
for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}(.*?)\\end\{\1\}", body, flags=re.S):
    lab = re.search(r"\\label\{(.*?)\}", m.group(2))
    if m.group(1).startswith("table"): tn += 1; n = tn
    else: fn += 1; n = fn
    if lab: labels[lab.group(1)] = n

# ---------- inline conversion
GREEK = {"delta": "δ", "Delta": "Δ", "kappa": "κ", "gamma": "γ", "pm": "±", "times": "×", "ge": "≥", "le": "≤", "approx": "≈", "rightarrow": "→",
         "cdot": "·", "ddagger": "‡", "S": "§", "sum": "Σ", "quad": "  ", "S ": "§", "dagger": "†"}
def group(s, i):
    """s[i] == '{' -> (content, index after '}')"""
    d = 0
    for j in range(i, len(s)):
        if s[j] == "{": d += 1
        elif s[j] == "}":
            d -= 1
            if d == 0: return s[i + 1:j], j + 1
    raise ValueError("unbalanced: " + s[i:i + 60])
def R(text, **f): return dict(t=text, **f)
def math(m, fmt):
    out = []; i = 0
    while i < len(m):
        c = m[i]
        if c == "\\":
            j = i + 1
            while j < len(m) and m[j].isalpha(): j += 1
            name = m[i + 1:j]
            if name == "":  # \, \! \{ \}
                ch = m[i + 1]; i += 2
                if ch == ",": out.append(R("\u2009", **fmt))
                elif ch in "{}": out.append(R(ch, **fmt))
                continue
            i = j
            if name == "mathrm":
                g, i = group(m, i); out += math(g, fmt)
            elif name in GREEK: out.append(R(GREEK[name], **fmt))
            else: raise ValueError("math cmd " + name)
        elif c in "^_":
            i += 1
            if m[i] == "{": g, i = group(m, i)
            else: g, i = m[i], i + 1
            for r in math(g, fmt): r = dict(r); r["sup" if c == "^" else "sub"] = True; out.append(r)
        elif c == "{": g, i = group(m, i); out += math(g, fmt)
        elif c == "}": i += 1
        elif c == "!": i += 1
        elif c == "-": out.append(R("\u2212", **fmt)); i += 1
        else: out.append(R(c, **fmt)); i += 1
    return out
def inline(s, fmt=None):
    fmt = fmt or {}; runs = []; i = 0; buf = ""
    def flush():
        nonlocal buf
        if buf: runs.append(R(buf, **fmt)); buf = ""
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([a-zA-Z]+)", s[i:])
            if m:
                name = m.group(1); i += len(m.group(0))
                if name in ("emph", "textbf", "texttt", "cite", "ref", "label", "textit"):
                    while i < len(s) and s[i] == " " and False: i += 1
                    g, i = group(s, i)
                    if name == "emph" or name == "textit": flush(); runs += inline(g, {**fmt, "i": True})
                    elif name == "textbf": flush(); runs += inline(g, {**fmt, "b": True})
                    elif name == "texttt": flush(); runs += inline(g.replace("\\_", "_"), {**fmt, "mono": True})
                    elif name == "cite": buf += "[" + ", ".join(str(cite_no[k.strip()]) for k in g.split(",")) + "]"
                    elif name == "ref": buf += str(labels[g])
                elif name in ("scriptsize", "centering", "small", "footnotesize"): pass
                elif name in GREEK: buf += GREEK[name]
                else: raise ValueError("cmd " + name + " in " + s[max(0, i - 40):i + 20])
            else:
                ch = s[i + 1]; i += 2
                if ch == "%": buf += "%"
                elif ch == "_": buf += "_"
                elif ch == "&": buf += "&"
                elif ch == "$": buf += "$"
                elif ch == ",": buf += "\u2009"
                elif ch == " ": buf += " "
                elif ch == "\n": buf += " "
                elif ch == "\\": buf += " "
                elif ch == "'": 
                    a = s[i]; i += 1; buf += {"a": "á", "e": "é", "o": "ó"}.get(a, a)
                elif ch == "!": pass
                elif ch in "{}#": buf += ch
                else: raise ValueError("esc " + ch)
        elif c == "$":
            j = s.index("$", i + 1); flush(); runs += math(s[i + 1:j], fmt); i = j + 1
        elif c == "{":
            g, i = group(s, i); flush(); runs += inline(g, fmt)
        elif c == "}": i += 1
        elif c == "~": buf += "\u00a0"; i += 1
        elif s.startswith("---", i): buf += "—"; i += 3
        elif s.startswith("--", i): buf += "–"; i += 2
        elif s.startswith("``", i): buf += "“"; i += 2
        elif s.startswith("''", i): buf += "”"; i += 2
        elif c == "`": buf += "‘"; i += 1
        elif c == "\n": buf += " "; i += 1
        elif c == "-" and i + 1 < len(s) and s[i + 1].isdigit() and (i == 0 or not (s[i - 1].isalnum())): buf += "\u2212"; i += 1
        else: buf += c; i += 1
    flush()
    # squeeze double spaces
    return runs

# ---------- xml helpers
def run_xml(r, size=None):
    p = ""
    if r.get("mono"): p += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    if r.get("b"): p += "<w:b/>"
    if r.get("i"): p += "<w:i/>"
    if size or r.get("mono"): p += '<w:sz w:val="%d"/><w:szCs w:val="%d"/>' % ((size or 18,) * 2)
    if r.get("sup"): p += '<w:vertAlign w:val="superscript"/>'
    if r.get("sub"): p += '<w:vertAlign w:val="subscript"/>'
    t = escape(r["t"])
    return "<w:r>%s<w:t xml:space=\"preserve\">%s</w:t></w:r>" % ("<w:rPr>%s</w:rPr>" % p if p else "", t)
def para(runs, style=None, ppr_extra="", size=None):
    ppr = ("<w:pStyle w:val=\"%s\"/>" % style if style else "") + ppr_extra
    runs = [r for r in runs]
    # collapse whitespace-only duplicates
    return "<w:p>%s%s</w:p>" % ("<w:pPr>%s</w:pPr>" % ppr if ppr else "", "".join(run_xml(r, size) for r in runs))
def ptxt(text, style=None, **f): return para([R(text, **f)], style)
def sect(cols, last=False):
    cs = '<w:cols w:num="2" w:space="461"/>' if cols == 2 else '<w:cols w:space="720"/>'
    return ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1210" w:bottom="1440" w:left="1210" w:header="720" w:footer="720" w:gutter="0"/>%s</w:sectPr>' % cs)
def sect_par(cols): return '<w:p><w:pPr><w:spacing w:after="0" w:line="20" w:lineRule="exact"/><w:rPr><w:sz w:val="2"/></w:rPr>%s</w:pPr></w:p>' % sect(cols)

# ---------- tables
def parse_tabular(tex):
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tex, flags=re.S); t = m.group(1)
    t = t.replace(r"\toprule", "").replace(r"\bottomrule", "")
    rows = []; pending_rule = False; header = True
    for chunk in re.split(r"\\\\", t):
        parts = chunk.split(r"\midrule")
        for k, part in enumerate(parts):
            if k > 0: pending_rule = True; header = False if rows else header
            part = part.strip()
            if not part: continue
            cells = []
            for cell in part.split("&"):
                cell = cell.strip(); mm = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", cell, flags=re.S)
                if mm: cells.append((int(mm.group(1)), mm.group(2)))
                else: cells.append((1, cell))
            rows.append(dict(cells=cells, rule_above=pending_rule, header=header)); pending_rule = False
    return rows
def table_xml(rows, width, sz):
    ncols = sum(c[0] for c in rows[0]["cells"]); nc = max(sum(c[0] for c in r["cells"]) for r in rows)
    maxlen = [1] * nc
    for r in rows:
        ci = 0
        for span, txt in r["cells"]:
            L = len("".join(x["t"] for x in inline(txt))) if span == 1 else 0
            maxlen[ci] = max(maxlen[ci], L); ci += span
    tot = sum(maxlen); w = [int(width * (m + 2) / (tot + 2 * nc)) for m in maxlen]; w[-1] += width - sum(w)
    x = ['<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/></w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>%s</w:tblGrid>' % (width, "".join('<w:gridCol w:w="%d"/>' % v for v in w))]
    last_header = max(i for i, r in enumerate(rows) if r["header"])
    for ri, r in enumerate(rows):
        x.append("<w:tr>"); ci = 0
        for span, txt in r["cells"]:
            cw = sum(w[ci:ci + span]); borders = ""
            if r["rule_above"] or ri == last_header + 1 and False: borders += '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            if ri == last_header: borders += '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            tcpr = '<w:tcW w:w="%d" w:type="dxa"/>%s%s' % (cw, '<w:gridSpan w:val="%d"/>' % span if span > 1 else "", "<w:tcBorders>%s</w:tcBorders>" % borders if borders else "")
            runs = inline(txt, {"b": True} if r["header"] else {})
            align = '<w:jc w:val="left"/>' if ci == 0 else '<w:jc w:val="center"/>'
            x.append("<w:tc><w:tcPr>%s</w:tcPr>%s</w:tc>" % (tcpr, para(runs, "TableHead" if r["header"] else "Tabletext", align, size=sz)))
            ci += span
        x.append("</w:tr>")
    x.append("</w:tbl>")
    return "".join(x)

# ---------- media
media = []   # (rid, filename, path)
def image_xml(path, width_emu, rid_no):
    if Image:
        im = Image.open(path); ratio = im.size[1] / im.size[0]
    else: ratio = 0.6
    h = int(width_emu * ratio); rid = "rIdFig%d" % rid_no; name = "figx%d.png" % rid_no
    media.append((rid, name, path))
    return ('<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="%d" cy="%d"/><wp:docPr id="%d" name="Picture %d"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="%s"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>' % (width_emu, h, 100 + rid_no, rid_no, name, rid, width_emu, h))

# ---------- body blocks
WIDE = ("table_quant_v2", "table_main", "table_dscaof", "table_effect", "table_rqc", "table_quant3")
out = []; sec_idx = 0; sub_idx = 0; fig_n = 0
EQ = {"kappa": [R("κ = 1 − "), R("Σ", ), R("ij", sub=True), R(" w"), R("ij", sub=True), R(" O"), R("ij", sub=True), R(" / "), R("Σ"), R("ij", sub=True), R(" w"), R("ij", sub=True), R(" E"), R("ij", sub=True), R(",   w"), R("ij", sub=True), R(" = (i − j)"), R("2", sup=True), R(" / 16        (1)")],
      "Delta": [R("Δ = κ"), R("APTOS test", sub=True), R(" − κ"), R("external", sub=True), R("        (2)")]}
i = 0; n = len(body)
def next_block_start(s, j):
    m = re.search(r"\n\s*\n|\n\\(?:section|subsection|begin)\b", s[j:])
    return j + m.start() if m else len(s)
while i < n:
    while i < n and body[i].isspace(): i += 1
    if i >= n: break
    if body.startswith(r"\section{", i):
        g, i = group(body, i + 8); sec_idx += 1; sub_idx = 0; out.append(para(inline(g), "Heading1"))
    elif body.startswith(r"\subsection{", i):
        g, i = group(body, i + 11); sub_idx += 1
        out.append(para([R("%s.  " % ("I II III IV V VI VII VIII IX X".split()[sub_idx - 1]))] + inline(g), "Heading2"))
    elif body.startswith(r"\begin{itemize}", i):
        j = body.index(r"\end{itemize}", i); blk = body[i + 15:j]; i = j + 13
        for it in re.split(r"\\item", blk)[1:]: out.append(para(inline(it.strip()), "BulletList"))
    elif body.startswith(r"\begin{equation}", i):
        j = body.index(r"\end{equation}", i); eq = body[i + 16:j]; i = j + 14
        key = "kappa" if "kappa" in eq and "frac" in eq else "Delta"
        out.append(para(EQ[key], "BodyTextIndent", '<w:jc w:val="center"/><w:ind w:firstLine="0"/>'))
    elif re.match(r"\\begin\{(table\*?)\}", body[i:]):
        env = re.match(r"\\begin\{(table\*?)\}", body[i:]).group(1); j = body.index(r"\end{%s}" % env, i); blk = body[i:j]; i = j + len(env) + 6
        cap = re.search(r"\\caption\{", blk); cg, _ = group(blk, cap.end() - 1)
        lab = re.search(r"\\label\{(.*?)\}", blk).group(1); num = labels[lab]
        inp = re.search(r"\\input\{(.*?)\}", blk)
        tex = open(os.path.join(base, inp.group(1)), encoding="utf8").read() if inp else blk
        rows = parse_tabular(tex); wide = bool(inp and any(k in inp.group(1) for k in WIDE)) or len(rows[0]["cells"]) > 5 or sum(c[0] for c in rows[0]["cells"]) > 5
        if wide:
            out.append(sect_par(2))
            out.append(para([R("Table %d.  " % num)] + inline(cg), "Caption", '<w:keepNext/>'))
            out.append(table_xml(rows, 9820, 16)); out.append(para([], "Normal", '<w:spacing w:before="120" w:after="0"/>'))
            out.append(sect_par(1))
        else:
            out.append(para([R("Table %d.  " % num)] + inline(cg), "Caption", '<w:keepNext/>'))
            out.append(table_xml(rows, 4679, 14)); out.append(para([], "Normal", '<w:spacing w:before="120" w:after="0"/>'))
    elif body.startswith(r"\begin{figure", i):
        env = re.match(r"\\begin\{(figure\*?)\}", body[i:]).group(1); j = body.index(r"\end{%s}" % env, i); blk = body[i:j]; i = j + len(env) + 6
        gp = re.search(r"\\includegraphics\[[^\]]*\]\{(.*?)\}", blk).group(1).replace(".pdf", ".png")
        cap = re.search(r"\\caption\{", blk); cg, _ = group(blk, cap.end() - 1); lab = re.search(r"\\label\{(.*?)\}", blk).group(1)
        fig_n += 1; out.append(image_xml(os.path.join(base, gp), 2900000, fig_n))
        out.append(para([R("Figure %d.  " % labels[lab])] + inline(cg), "Caption"))
    else:
        j = next_block_start(body, i); text = body[i:j].strip(); i = j
        if text:
            # an embedded figure/table right after text without blank line is handled by next loop
            out.append(para(inline(text), "BodyTextIndent"))
# ---------- front matter and references
kws = [k.strip() for k in keywords.split(",")]; kws = sorted(kws, key=str.lower); kws = [kws[0][0].upper() + kws[0][1:]] + kws[1:]
d = zipfile.ZipFile(tpl).read("word/document.xml").decode("utf8")
head = d[:d.index("<w:body>") + 8]
def acell(name, aff, mail, w):
    return ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:pStyle w:val="AuthorData"/></w:pPr><w:r><w:t>%s</w:t></w:r><w:r><w:br/></w:r><w:r><w:rPr><w:i/></w:rPr><w:t>%s</w:t></w:r><w:r><w:br/></w:r><w:r><w:t>%s</w:t></w:r></w:p></w:tc>' % (w, escape(name), escape(aff), escape(mail)))
aff = "Dept. of Computer Science and Engineering, Graphic Era (Deemed to be) University, Dehradun, India"
front = ('<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblLook w:val="01E0" w:firstRow="1" w:lastRow="1" w:firstColumn="1" w:lastColumn="1" w:noHBand="0" w:noVBand="0"/></w:tblPr><w:tblGrid><w:gridCol w:w="4910"/><w:gridCol w:w="4910"/></w:tblGrid>'
         '<w:tr><w:tc><w:tcPr><w:tcW w:w="9820" w:type="dxa"/><w:gridSpan w:val="2"/></w:tcPr>' + para(inline(title), "papertitle") + '<w:p/></w:tc></w:tr><w:tr>'
         + acell("Shaifali Verma", aff, "shaifaliverma1052@gmail.com", 4910) + acell("Shailendra Narayan Singh", aff, "sns2033@gmail.com", 4910) + '</w:tr></w:tbl><w:p/><w:p/>'
         '<w:p><w:pPr><w:sectPr><w:footerReference w:type="first" r:id="rId11"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1210" w:bottom="1440" w:left="1210" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:space="720"/><w:titlePg/></w:sectPr></w:pPr></w:p>')
front += para([R("Abstract - ")] + inline(abstract), "Abstract", '<w:rPr><w:rFonts w:eastAsia="SimSun"/></w:rPr>') + '<w:p><w:pPr><w:pStyle w:val="Abstract"/></w:pPr></w:p>'
front += para([R("Index Terms - ")] + [R(", ".join(kws))], "Abstract") + '<w:p><w:pPr><w:pStyle w:val="Abstract"/></w:pPr></w:p>'
refs = [para([R("[%d] " % (k + 1))] + inline(txt.strip()), "Heading3", '<w:spacing w:after="120"/>') for k, (key, txt) in enumerate(bibs)]
authors = [para(inline("About the Authors"), "Heading1"),
           para([R("Shaifali Verma", b=True), R(" [MISSING: author biography, position and degree].")], "BodyTextIndent"),
           para([R("Shailendra Narayan Singh", b=True), R(" [MISSING: author biography, position and degree].")], "BodyTextIndent")]
final = '<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1210" w:bottom="1440" w:left="1210" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:num="2" w:space="461"/></w:sectPr>'
doc = head + front + "".join(out) + para(inline("References"), "Heading1") + "".join(refs) + "".join(authors) + final + "</w:body></w:document>"
# ---------- package
tmp = tempfile.mkdtemp(); zipfile.ZipFile(tpl).extractall(tmp)
open(tmp + "/word/document.xml", "w", encoding="utf8").write(doc)
# strip template instruction comments
for cfn, pat in (("comments.xml", r"<w:comment\b.*?</w:comment>"), ("commentsExtended.xml", r"<w15:commentEx\b[^>]*/>"), ("commentsIds.xml", r"<w16cid:commentId\b[^>]*/>")):
    p = tmp + "/word/" + cfn
    if os.path.exists(p): open(p, "w", encoding="utf8").write(re.sub(pat, "", open(p, encoding="utf8").read(), flags=re.S))
rels = open(tmp + "/word/_rels/document.xml.rels", encoding="utf8").read()
for rid, name, path in media:
    shutil.copy(path, tmp + "/word/media/" + name)
    rels = rels.replace("</Relationships>", '<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/%s"/></Relationships>' % (rid, name))
open(tmp + "/word/_rels/document.xml.rels", "w", encoding="utf8").write(rels)
if os.path.exists(outpath): os.remove(outpath)
with zipfile.ZipFile(outpath, "w", zipfile.ZIP_DEFLATED) as z:
    ct = os.path.join(tmp, "[Content_Types].xml"); z.write(ct, "[Content_Types].xml")
    for root, _, files in os.walk(tmp):
        for f in files:
            full = os.path.join(root, f); arc = os.path.relpath(full, tmp)
            if arc != "[Content_Types].xml": z.write(full, arc)
print("wrote", outpath, "tables", tn, "figures", fn, "refs", len(bibs))
