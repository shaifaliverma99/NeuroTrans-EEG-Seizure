"""Builds the paper inside Full-Paper-template.docx (styles, two-column layout and caption rules come from the template).
All numbers come from ../numbers.tex, ../ieee/rho.tex and the generated tab_*.tex files; references come from ../../references.bib.
Run: python build_docx.py  ->  Paper_template_format.docx
"""
import copy
import re
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
FC = HERE.parent
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/shaifali/Full-Paper-template.docx")
OUT = HERE / "Paper_template_format.docx"

# ----------------------------------------------------------------------------- numbers (macros)
def clean(v):
    v = v.replace(r"\%", "%").replace("$", "").replace("--", "\u2013").replace(r"\,", "\u2009").replace(r"\ ", " ")
    v = re.sub(r"\\emph\{([^}]*)\}", r"\1", v)
    return v.strip()

M = {}
for f in (FC / "numbers.tex", FC / "ieee" / "rho.tex"):
    for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*?)\}(?=\s*(?:\\newcommand|$))", f.read_text(), re.S | re.M):
        M[k] = clean(v)
M["balaccrange"] = "0.71\u20130.75"

# ----------------------------------------------------------------------------- tables (parsed from generated .tex)
def tex_cell(c):
    c = c.strip().rstrip("\\").strip()
    c = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", c).replace(r"\pm", "\u00b1").replace(r"\Delta", "\u0394")
    c = c.replace("$", "").replace(r"\quad", "").replace(r"\_", "_").replace(r"\ ", " ").replace(r"\%", "%").replace("--", "\u2013")
    c = c.replace("\u2013\u2013", "\u2013")
    return re.sub(r"\s+", " ", c).strip()

def read_tab(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if "&" in line:
            rows.append([tex_cell(x) for x in line.split("&")])
    return rows

main_rows = read_tab(FC / "ieee" / "tab_ieee_main.tex")[1:]      # Model, AUROC, AUPRC, Ev sens, FA/h, SzC sens, SzC FP/day
paired_rows = read_tab(FC / "tab_paired.tex")[1:]               # vs, d, CI, p, holm, k
ctrl_rows = read_tab(FC / "tab_ctrl.tex")[1:]                   # variant, AUPRC, event sens, FA/h
ablp_rows = read_tab(FC / "tab_abl_paired.tex")[1:]             # variant, vs, d, CI, p, holm, k
pilot_rows = read_tab(FC / "tab_pilot_vs_full.tex")[2:]         # model, pilot AUROC, AUPRC, full AUROC, AUPRC (skip two header rows)

SHORT = {"Random forest": "Random forest", "kNN": "kNN", "SVM": "SVM", "1-D CNN": "1-D CNN", "TCN-BiGRU": "TCN-BiGRU",
         "SE-TCN-BiGRU": "SE-TCN-BiGRU", "NeuroTrans-Net (full)": "Multi-expert network"}
def short(n):
    return SHORT.get(n, n)

# ----------------------------------------------------------------------------- references
def parse_bib(path):
    text = Path(path).read_text()
    ents = {}
    for blk in re.split(r"\n(?=@)", text):
        m = re.match(r"@(\w+)\{([^,]+),", blk)
        if not m:
            continue
        typ, key = m.group(1).lower(), m.group(2)
        body = blk[m.end():]
        fields, i = {}, 0
        while True:
            fm = re.compile(r"\s*,?\s*(\w+)\s*=\s*").match(body, i)
            if not fm:
                break
            j = fm.end()
            if j < len(body) and body[j] == "{":
                depth, k = 0, j
                while k < len(body):
                    if body[k] == "{":
                        depth += 1
                    elif body[k] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                fields[fm.group(1).lower()] = body[j + 1:k]
                i = k + 1
            else:
                km = re.compile(r"[^,}]*").match(body, j)
                fields[fm.group(1).lower()] = km.group(0).strip()
                i = km.end()
        ents[key] = (typ, fields)
    return ents

BIB = parse_bib(FC.parent / "references.bib")

def deb(s):
    s = re.sub(r"\\[A-Za-z]+\s*", "", s) if "\\L" in s else s
    s = s.replace("\\_", "_").replace("{", "").replace("}", "").replace("--", "\u2013").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()

def fmt_authors(a):
    parts = [p.strip() for p in re.split(r"\s+and\s+", a)]
    et_al = False
    if parts and parts[-1] in ("others", "{others}"):
        et_al = True
        parts = parts[:-1]
    names = []
    for p in parts:
        p = deb(p)
        if "," in p:
            last, first = [x.strip() for x in p.split(",", 1)]
        else:
            toks = p.split()
            last, first = toks[-1], " ".join(toks[:-1])
        ini = " ".join(t[0] + "." for t in re.split(r"[\s\-]+", first) if t and t[0].isalpha())
        names.append(f"{ini} {last}".strip())
    if len(names) >= 3 or et_al:
        return names[0] + " et al."
    return " and ".join(names)

def ref_segments(key):
    typ, f = BIB[key]
    au = fmt_authors(f.get("author", ""))
    title = deb(f.get("title", ""))
    yr = f.get("year", "")
    pages = deb(f.get("pages", ""))
    seg = []
    doi = f.get("doi")
    tail_doi = f" doi: {deb(doi)}." if doi else ""
    if typ == "article":
        seg.append((f"{au}, \u201c{title},\u201d ", False))
        seg.append((deb(f.get("journal", "")), True))
        bits = []
        if f.get("volume"):
            bits.append(f"vol. {deb(f['volume'])}")
        if f.get("number"):
            bits.append(f"no. {deb(f['number'])}")
        if pages:
            bits.append(("pp. " if "\u2013" in pages else "p. ") + pages)
        bits.append(yr)
        seg.append((", " + ", ".join(bits) + "." + tail_doi, False))
    elif typ == "inproceedings":
        bt = deb(f.get("booktitle", ""))
        seg.append((f"{au}, \u201c{title},\u201d in ", False))
        seg.append((bt, True))
        bits = [yr]
        if pages:
            bits.append("pp. " + pages)
        seg.append((", " + ", ".join(bits) + "." + tail_doi, False))
    elif typ == "phdthesis":
        seg.append((f"{au}, \u201c{title},\u201d Ph.D. dissertation, {deb(f.get('school', ''))}, {yr}.", False))
    else:  # misc / dataset
        extra = deb(f.get("howpublished") or f.get("note") or "")
        seg.append((f"{au}, \u201c{title},\u201d {extra + ', ' if extra else ''}{yr}." + tail_doi if yr else f"{au}, \u201c{title}.\u201d {extra}", False))
    return seg

CITED = []  # keys in order of first citation

def cite(keys):
    nums = []
    for k in keys.split(","):
        k = k.strip()
        if k not in BIB:
            raise KeyError(k)
        if k not in CITED:
            CITED.append(k)
        nums.append(CITED.index(k) + 1)
    nums = sorted(set(nums))
    # template rule: each citation is its own bracketed number, e.g. [3], [4], [5] (no ranges)
    out = [f"[{n}]" for n in nums]
    return ", ".join(out)

def expand(text):
    text = re.sub(r"\{c:([^}]+)\}", lambda m: cite(m.group(1)), text)
    text = re.sub(r"\{m:(\w+)\}", lambda m: M[m.group(1)], text)
    return text

# ----------------------------------------------------------------------------- document helpers
doc = docx.Document(str(TEMPLATE))
body = doc.element.body
children = list(body.iterchildren())

# --- strip comments (instructions) from the part of the template we keep
for el in body.iter():
    pass
for tag in ("commentRangeStart", "commentRangeEnd", "commentReference"):
    for el in list(body.iter(qn(f"w:{tag}"))):
        parent = el.getparent()
        if tag == "commentReference":
            parent = parent.getparent() if parent.tag == qn("w:r") else parent
            el = el.getparent() if el.getparent().tag == qn("w:r") else el
        el.getparent().remove(el)
for rid, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith("/comments") or rel.reltype.endswith("commentsExtended") or rel.reltype.endswith("commentsIds") or "commentsIds" in rel.reltype:
        del doc.part.rels[rid]

# --- title table
tbl = doc.tables[0]
title_p = tbl.rows[0].cells[0].paragraphs[0]
for r in list(title_p.runs):
    r._r.getparent().remove(r._r)
title_p.add_run("Evaluating a Multi-Expert Seizure Detector on Unseen Patients: A Pre-Registered Study on CHB-MIT")
authors = [("Shaifali Verma", "shaifaliverma1052@gmail.com"),
           ("Prof. (Dr.) Shailendra Narayan Singh", "shailendranarayansingh.cse@geu.ac.in"),
           ("Dr. Deepak Asrani", "deepakasrani.cse@geu.ac.in")]
for cell, (name, mail) in zip(tbl.rows[1].cells, authors):
    p = cell.paragraphs[0]
    for r in list(p._p):
        if r.tag != qn("w:pPr"):
            p._p.remove(r)
    p.add_run(name).add_break()
    r = p.add_run("Department of Computer Science and Engineering,")
    r.italic = True
    r.add_break()
    r = p.add_run("Graphic Era (Deemed to be) University, Dehradun, India")
    r.italic = True
    r.add_break()
    em = p.add_run(mail)
    em.font.size = Pt(9)

# --- abstract + index terms
paras = [c for c in children if c.tag == qn("w:p")]
abs_p = docx.text.paragraph.Paragraph(children[4], doc)
idx_p = docx.text.paragraph.Paragraph(children[6], doc)
def set_text(p, text):
    for r in list(p._p):
        if r.tag != qn("w:pPr"):
            p._p.remove(r)
    p.add_run(text)

ABSTRACT = ("Abstract - A seizure detector is only useful if it works on patients it has not seen before. We tested whether a more complex neural "
            "network, built from several expert parts, detects seizures better than a simple one-dimensional convolutional neural network. We fixed "
            "this question, and the rule for judging it, before running any experiment. We used the CHB-MIT electroencephalography database, which "
            "has 24 case folders from 23 different people. We trained seven detectors, each with three random seeds, and tested every one on a patient "
            "it had never seen, one patient at a time. The complex network was not better than the simple network. A random forest had the highest "
            "average score, but not by a significant margin. Which model did best changed from patient to patient, and patients differed from each "
            "other more than models did. In extra tests, removing two parts of the complex network, the adversarial head and the learned gate, "
            "improved the scores. We do not propose a new model and do not claim the best results.")
set_text(abs_p, ABSTRACT)
set_text(idx_p, "Index Terms - Electroencephalography, leave-one-patient-out evaluation, pre-registration, seizure detection")
print("abstract words:", len(ABSTRACT.split()) - 2)

# --- remove template body text after index terms (keep final sectPr)
keep_until = 6
sect = body.find(qn("w:sectPr"))
for el in list(body.iterchildren()):
    idx = children.index(el) if el in children else None
    if idx is not None and idx > keep_until and el.tag != qn("w:sectPr"):
        body.remove(el)

# --- builders
def para(style, text="", align=None):
    p = doc.add_paragraph(style=style)
    if text:
        add_runs(p, text)
    if align is not None:
        p.alignment = align
    return p

def add_runs(p, text):
    text = expand(text)
    for i, chunk in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not chunk:
            continue
        r = p.add_run(chunk)
        if i % 2 == 1:
            r.bold = True

def h1(t):
    para("Heading 1", t)

def h2(t):
    para("Heading 2", t)

def body_p(t):
    para("Body Text Indent", t)

def bullets(items):
    for it in items:
        para("BulletList", it)

def set_cell(cell, text, style, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=8):
    p = cell.paragraphs[0]
    p.style = doc.styles[style]
    p.alignment = align
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.font.name = "Times New Roman"

def make_table(header, rows, widths, size=8):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = 1
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "2"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "auto")
        borders.append(e)
    tblPr.append(borders)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "45"); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
    for ci, h in enumerate(header):
        set_cell(t.rows[0].cells[ci], h, "Table Head", bold=True, size=size)
    for ri, row in enumerate(rows, start=1):
        for ci, v in enumerate(row):
            set_cell(t.rows[ri].cells[ci], v, "Table text", align=(WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER), size=size)
    scale = min(1.0, 3.2 / sum(widths))
    widths = [w * scale for w in widths]
    t.autofit = False
    tw = tblPr.find(qn("w:tblW"))
    if tw is None:
        tw = OxmlElement("w:tblW"); tblPr.append(tw)
    tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(int(sum(widths) * 1440)))
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))
    for row in t.rows:
        for ci, w in enumerate(widths):
            row.cells[ci].width = Inches(w)
    for ri, row in enumerate(t.rows):
        for c in row.cells:
            for pp in c.paragraphs:
                pp.paragraph_format.keep_with_next = ri < len(t.rows) - 1
        trp = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trp.append(cs)
    tr0 = t.rows[0]._tr
    trPr = tr0.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); trPr.append(h)
    return t

TABN = [0]
FIGN = [0]
def table(caption, header, rows, widths, size=8):
    TABN[0] += 1
    cp = para("Caption", f"Table {TABN[0]}.  {caption}")
    cp.paragraph_format.keep_with_next = True
    make_table(header, rows, widths, size)
    sp = doc.add_paragraph(style="Body Text Indent")
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.line_spacing = Pt(5)
    sp.paragraph_format.first_line_indent = Pt(0)
    return TABN[0]

EQN = [0]
def eq(parts):
    """Equation paragraph: centred expression, number in parentheses flush right (template rule). parts = [(text, 'sub'|'sup'|None), ...]"""
    from docx.enum.text import WD_TAB_ALIGNMENT
    EQN[0] += 1
    p = doc.add_paragraph(style="Body Text Indent")
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(3); pf.space_after = Pt(3)
    pf.tab_stops.add_tab_stop(Inches(1.55), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(3.2), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    for text, mode in parts:
        r = p.add_run(text)
        r.italic = True if mode is None and text.strip() and text.strip()[0].isalpha() and len(text.strip()) <= 2 else None
        if mode == "sub":
            r.font.subscript = True
        elif mode == "sup":
            r.font.superscript = True
    p.add_run(f"\t({EQN[0]})")
    return EQN[0]

def figure(img, width_in, caption):
    FIGN[0] += 1
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img), width=Inches(width_in))
    para("Caption", f"Figure {FIGN[0]}.  {caption}")
    return FIGN[0]

SZ = [float(r[6].split("\u00b1")[0]) for r in main_rows]
M["szlo"], M["szhi"] = f"{min(SZ):.1f}", f"{max(SZ):.1f}"
# ----------------------------------------------------------------------------- content
h1("Introduction")
body_p("Epilepsy is a brain disorder. Doctors diagnose it from, among other things, at least two seizures with no clear trigger, more than 24 hours apart {c:fisher2014}. "
       "Reading many hours of electroencephalography (EEG) recordings to find seizures takes a long time, so automatic detection is an active research topic {c:siddiqui2020}. "
       "But a detector only helps if it also works on new patients. A common mistake is to put recordings from the same patient into both training and testing. "
       "The model then learns to recognise the patient instead of the seizure, and the scores look better than they really are {c:brookshire2024}. "
       "There are now guidelines for testing and scoring seizure detectors properly {c:beniczky2018,dan2025szcore}.")
body_p("We use CHB-MIT {c:guttag2010chbmit,goldberger2000,shoeb2009}, a public EEG database of children with epilepsy. It lists one person twice (chb01 and chb21, recorded about 1.5 years apart), "
       "so we treat them as one subject. We first ran a small pilot with five patients, where a multi-expert network did not beat simple baselines. "
       "Five patients are too few for a proper statistical test, though (the smallest possible exact Wilcoxon p value is 0.0625). "
       "So we repeated the study on the whole database, and we fixed the analysis plan before we started.")
body_p("**What is missing.** Other studies on CHB-MIT often use different patients, scoring rules and thresholds, so their results are hard to compare {c:ali2024,chung2026,zhang2024bspc}. "
       "Few of them report confidence intervals across patients. Models that combine several kinds of EEG input with a gate {c:ahmad2026} are also rarely compared with simple baselines under one fair protocol. "
       "The closest method we found {c:ahmad2026} avoids data leakage, but it tests on a cleaned set of windows with equal numbers of seizure and non-seizure examples. "
       "That cannot show how many false alarms a detector gives in real use, where seizures are rare. Among the papers we could read, we found none that fixed its main comparison in advance and tested a multi-expert network on every CHB-MIT patient "
       "while keeping all seizure-free hours and using patient-level statistics. Our search was not systematic, so this only describes what we found. It does not prove that no such study exists.")
body_p("**What we did.** We left out one patient at a time, trained seven detectors on the rest, and compared the multi-expert network with a one-dimensional convolutional neural network (CNN) using the rule we wrote down in advance. "
       "Then we removed parts of the network one by one to see which ones matter, and we checked how much the results depend on the patient, the random seed and the scoring method. "
       "Our main contributions are the following:")
bullets(["A reproducible test protocol for all of CHB-MIT, in which no patient appears in both training and testing, scored in two ways.",
         "A main comparison that was fixed in advance and is reported whichever way it came out, with confidence intervals across patients.",
         "Seven models and five ablation controls, which show that patients differ more than models do.",
         "Open code and results for every fold, so every table can be regenerated."])
body_p("We do not claim a new architecture. Every part of the network is already published, and a closely related method that combines waveform, short-time Fourier transform (STFT) and continuous wavelet transform (CWT) experts "
       "with a confidence gate exists {c:ahmad2026}. We also do not claim that the detector is ready for clinical use, or that it beats other published work.")
h1("Related Work")
body_p("**Evaluation of seizure detectors.** How seizure events are scored changes the reported performance of a detector {c:temko2011}. For rare events, precision\u2013recall curves are often preferred to ROC curves {c:saito2015}, "
       "although others argue that the area under the ROC curve is not distorted by class imbalance {c:richardson2024}. We report both, and we give the seizure prevalence next to every area under the precision\u2013recall curve (AUPRC), "
       "because a random detector scores exactly its prevalence.")
body_p("**Detection in new patients.** Researchers have tried transfer learning {c:zhang2020transfer} and unsupervised domain adaptation {c:wang2024uda} for cross-subject seizure detection, "
       "and domain adaptation for cross-subject seizure prediction {c:jemal2024}. Other work uses adversarial training to remove patient identity from the learned features {c:ganin2016,yang2023,zhang2024bspc}. "
       "Convolution\u2013transformer encoders, first built for speech {c:gulati2020}, can also be applied to EEG windows.")
body_p("**Closest work.** Ahmad et al. {c:ahmad2026} describe the closest method we found. They turn each 1-s EEG window into a waveform image, a spectrogram and a scalogram, and train a pretrained CNN expert on each. "
       "A small neural network fuses the experts\u2019 output probabilities, and a confidence rule lets one expert decide alone when it is very confident. They evaluate on CHB-MIT with patient-specific, patient-wise five-fold and leave-one-patient-out protocols. "
       "Their data differ strongly from ours. They use only recordings that contain seizures, filter out artefacts and ambiguous windows before splitting the data, and undersample to a perfectly balanced set of 2,598 windows "
       "(1,299 seizure and 1,299 non-seizure). They report window-level metrics, but we found no false-alarm rate, AUPRC or event-level score. Our network is trained end to end with a learned gate. "
       "Because confidence-gated fusion over waveform, STFT and CWT experts is their idea, we make no novelty claim for it. Ali et al. {c:ali2024} use subject-wise leave-one-out evaluation with a random forest on CHB-MIT; we read that paper in full, and it is another close protocol.")

h1("Methodology")
body_p("Figure 1 gives an overview of the method. We asked one question, whether a multi-expert network detects seizures better in new patients than a simple CNN, and we built the whole pipeline around testing it fairly. "
       "The pipeline has five steps:")
figure(HERE / "fig_flow_col.png", 3.2,
       "Study flow. Early stopping and the decision threshold use the two validation patients only; the test patient is used once. Thick boxes mark the protocol and the pre-registered statistics.")

for item in ["Prepare the data. Check every recording, keep the 18 shared channels, filter and normalise the signals, and cut them into labelled 4-s windows (Sections I and II).",
             "Hold out one patient at a time. The held-out patient is used only for testing, two other patients are used only for validation, and everyone else is used for training (Section III).",
             "Train the detectors. Train seven models, including the multi-expert network and five ablated versions of it, each with three random seeds (Section IV).",
             "Score the decisions. Turn the probabilities into alarms and count detected seizures and false alarms with two scoring systems (Section V).",
             "Compare the models. Use subject-level statistics and a decision rule that was fixed before any result existed (Section VI)."]:
    para("NumberedList", item)
h2("I.  Data")
body_p("We use CHB-MIT v1.0.0 {c:guttag2010chbmit,goldberger2000,shoeb2009,pollard2026}, which has 24 case folders and 686 EDF files. We checked every file against the official SHA-256 sums. "
       "Because chb01 and chb21 are the same person, there are {m:nsubj} subjects, and all statistics treat the subject as the unit. We processed 673 of the 686 files. "
       "Ten chb24 files are not listed in that case\u2019s summary, and three chb12 files were skipped because their channel names differ. The skipped chb12 files contain 13 of the 198 annotated seizures, so {m:nseiz} seizures are evaluated.")
h2("II.  Preprocessing")
body_p("We use the 18 bipolar channels common to all recordings, sampled at 256 Hz, with a 0.5\u201340 Hz band-pass filter {c:gramfort2013} and a label-free normalisation applied to each recording. "
       "The EEG is cut into 4-s windows, and a window is labelled as seizure if at least 2 s of it overlap an annotation. We keep all seizure-free files, which gives 873,537 windows. "
       "Seizure prevalence in the test data ranges from {m:prevmin} to {m:prevmax} (mean {m:prev}). Accuracy is therefore uninformative and is not reported, since a detector that never fires would score above 98%.")
h2("III.  Test protocol")
body_p("For each of the 24 test folders, two other subjects (drawn separately for each seed) decide when to stop training and which decision threshold to use. All remaining subjects are used for training. "
       "When chb01 is the test patient, chb21 is excluded from training, and vice versa. Every fold is run with three seeds. We average the seeds for each subject and report the standard deviation across subjects. "
       "No hyper-parameter was tuned on a test fold. The training sets contain between {m:ntrainposmin} and {m:ntrainposmax} seizure windows.")
h2("IV.  Models")
body_p("The classical models use hand-crafted features (band power, line length, Hjorth parameters, entropy and synchrony): a random forest with 300 trees {c:breiman2001}, a kNN classifier with k = 15, "
       "and a support vector machine (SVM) with an RBF kernel {c:cortes1995}. The neural baselines are a 1-D CNN ({m:nparamscnn} M parameters) in the style of compact EEG networks {c:lawhern2018,schirrmeister2017}, "
       "a temporal convolutional network with a bidirectional gated recurrent unit (TCN-BiGRU) {c:lea2017,cho2014}, and a version of it with squeeze-and-excitation blocks {c:hu2018}. "
       "They are trained with focal loss {c:lin2017} and the AdamW optimiser for at most 30 epochs, stopping after 6 epochs without improvement.")
body_p("The multi-expert network ({m:nparamsnt} M parameters) combines published ideas. A temporal expert uses attention, dilated convolutions and a Conformer block {c:gulati2020}. "
       "Two more experts are CNNs on STFT and CWT {c:torrence1998} images, and a fourth is a small network on the hand-crafted features. A soft gate weights the four experts using each expert\u2019s confidence, "
       "and a gradient-reversal head {c:ganin2016} discourages patient-specific features. Five ablation controls remove the STFT and CWT experts, the adversarial head, the gate (replaced by a plain merge), "
       "the gate\u2019s confidence input, or replace the gate by a plain mean of the experts. The last two controls were added after the main run and use the same protocol.")
h2("V.  Scoring")
body_p("Probabilities are smoothed over 3 windows, and an alarm requires 2 consecutive positive windows. The threshold is the value that maximises the F1 score on the validation subjects. "
       "In our own event scoring, a seizure counts as detected if an alarm falls within 10 s of its start or end; alarms closer than 30 s are merged, and false alarms are counted per hour of recording. "
       "We also re-score the same decisions with SzCORE {c:dan2025szcore}, which counts false positives per day. Precision is undefined when a fold predicts no positive window ({m:nprecnan} of {m:nfoldsmodels} results); "
       "we average over the defined values. The two main event measures are, in words, the share of annotated seizures that were detected and the number of false alarms per hour of recording:")
eq([("Event sensitivity = detected / annotated seizures", None)])
eq([("FA/h = false alarms / hours recorded", None)])
body_p("A random detector scores an AUPRC equal to the seizure prevalence, which is the number of seizure windows divided by all windows.")
h2("VI.  Statistical analysis")
body_p("The pre-registered main comparison is the multi-expert network against the 1-D CNN. For each subject s, we take the difference in AUPRC, averaged over the three seeds, as in (3), and then its mean over the N = 23 subjects, as in (4):")
eq([("\u0394", None), ("s", "sub"), (" = AUPRC", None), ("network", "sub"), ("(s) \u2212 AUPRC", None), ("CNN", "sub"), ("(s)", None)])
eq([("\u0394AUPRC = (1/N) \u03a3", None), ("s", "sub"), (" \u0394", None), ("s", "sub")])
body_p("We test this with a two-sided Wilcoxon signed-rank test {c:wilcoxon1945} and a 95% bootstrap interval (10,000 resamples of subjects). We count the network as an improvement only if the interval excludes zero in its favour and p < 0.05. All other comparisons are exploratory and use Holm correction. "
       "The plan was committed to the repository before the first fold was trained.")

h2("VII.  Implementation")
body_p("The neural models use a learning rate of 0.002, weight decay of 0.01, dropout of 0.3 and a batch size of 512, with bf16 mixed precision. Each epoch uses all seizure windows and a random subsample of the seizure-free windows. "
       "The classical models are capped at 40,000 training windows. All runs used one NVIDIA B200 GPU slice with PyTorch 2.7, scikit-learn 1.6.1, MNE 1.12.1 and the timescoring package for SzCORE. "
       "A fixed random seed (0, 1 or 2) controls every run, and the settings are stored with each fold result.")

h1("Results")
h2("I.  Main comparison")
body_p("The mean difference in AUPRC between the multi-expert network and the CNN is {m:primdiff} (95% CI [{m:primlo}, {m:primhi}], p = {m:primp}), and the network is better in {m:primk} subjects. "
       "Under the frozen rule, the network {m:verdict}. The interval allows a loss of 0.09 or a gain of 0.06, so the data show neither equivalence nor a difference.")
body_p("Table 1 lists the main results. The random forest has the highest mean AUROC ({m:aurocrf}) and AUPRC ({m:auprcrf}). The network reaches {m:aurocneurotrans} and {m:auprcneurotrans}, and the CNN reaches {m:auprccnnoned} AUPRC. "
       "The test data contain {m:nseiz} seizures in about {m:hours} hours of recording. The gaps between models (at most about 0.11 AUPRC) are much smaller than the spread across subjects (about 0.3). "
       "Only one secondary comparison has a raw p < 0.05, namely the network over kNN (+0.075, p = 0.016), and it does not survive Holm correction (Table 2). Event false alarms range from {m:fahtcnbigru} to {m:fahsvm} per hour (Table 1). Under the SzCORE rules, the models produce {m:szlo} to {m:szhi} false positives per day, and their ranking differs from the ranking by AUPRC.")
table("Main results, mean \u00b1 standard deviation across 23 subjects. FA/h = false alarms per hour.",
      ["Model", "AUROC", "AUPRC", "Event sens.", "FA/h"],
      [[short(r[0])] + [r[i].replace(" \u00b1 ", "\u00b1") for i in (1, 2, 3, 4)] for r in main_rows], [0.92, 0.56, 0.56, 0.56, 0.6], size=7)
table("Paired AUPRC difference, network minus comparator (p = Wilcoxon p value). The CNN is the pre-registered test (n/a: no correction); the rest are exploratory.",
      ["Comparator", "\u0394 AUPRC", "95% CI", "p", "Holm p"],
      [[r[0], r[1], r[2], r[3], r[4]] for r in paired_rows], [0.98, 0.48, 0.85, 0.4, 0.49], size=7)

h2("II.  Differences between patients")
body_p("For a single subject, AUPRC ranges from about 0.00 to 0.82\u20130.95, depending on the model, and the best model changes from subject to subject (Figure 2). "
       "For six subjects (chb06, chb12, chb13, chb14, chb16 and chb17), even the best of the seven models stays below 0.10 AUPRC. For chb06, chb14 and chb16 it stays below 0.01. "
       "We did not investigate why these subjects fail. Seizure type, artefacts and electrode montage are possible causes, and this would be the most useful next analysis.")
figure(HERE / "docx_persubject.png", 3.2, "Test AUPRC for each held-out subject (three seeds averaged; chb01 and chb21 merged), sorted by the 1-D CNN. Six subjects stay below 0.10 for every model.")
body_p("Chance-level AUPRC equals the prevalence, so with prevalence between 0.07% and 1.4% even a small AUPRC carries information. Prevalence does not explain which subjects fail (Figure 3). "
       "Across the 23 subjects, the Spearman correlation between prevalence and AUPRC is {m:rhorf} (p = {m:rhoprf}) for the random forest, {m:rhocnnoned} (p = {m:rhopcnnoned}) for the CNN and "
       "{m:rhoneurotrans} (p = {m:rhopneurotrans}) for the network. We therefore see no relation.")
figure(HERE / "docx_prev.png", 2.45, "Test AUPRC against seizure prevalence for each subject (logarithmic horizontal axis). The dotted line is chance level.")

h2("III.  Ablations (exploratory)")
body_p("Removing the STFT and CWT experts changes mean AUPRC by {m:dauprcablnovision}, which is indistinguishable from zero (Table 3). Removing the adversarial head raises it by {m:dauprcablnoadv} "
       "(95% CI [{m:postloablnoadvvsneurotrans}, {m:posthiablnoadvvsneurotrans}], Holm p = {m:posthablnoadvvsneurotrans}, better in {m:kdauprcablnoadv} subjects), and replacing the gate by a plain merge raises it by "
       "{m:dauprcablnogate} (Holm p = {m:posthablnogatevsneurotrans}). Removing only the gate\u2019s confidence input changes it by {m:postdablgatenoconfvsneurotrans} (no difference), while a plain mean of the experts raises it by "
       "{m:postdablmeanfusionvsneurotrans} (Holm p = {m:posthablmeanfusionvsneurotrans}). The learned gate therefore adds nothing over simple averaging here. We chose these comparisons after seeing the main result, "
       "so they need confirmation on independent data. The best variant (AUPRC {m:auprcablnoadv}) is not significantly better than the CNN or the random forest, and it should not be quoted as the performance of a new model.")
ab = {r[0]: r for r in ctrl_rows}
abp = {r[0]: r for r in ablp_rows if r[1].startswith("NeuroTrans")}
order = [("NeuroTrans-Net (full)", "Full network (reference)"), ("w/o STFT+CWT experts", "No STFT/CWT experts"), ("w/o adversarial head", "No adversarial head"),
         ("w/o confidence gate (plain merge)", "No gate (plain merge)"), ("gate without confidence input", "Gate, no confidence input"), ("plain mean of experts", "Plain mean of experts")]
rows = []
for k, lab in order[1:]:
    a = ab[k]
    pr = abp.get(k)
    rows.append([lab, a[1].replace(" \u00b1 ", "\u00b1"), pr[2], pr[5]])
table("Ablation controls: mean AUPRC (\u00b1 standard deviation across subjects), difference from the full network, and Holm-corrected p value (seven post-hoc comparisons). Baseline: the full network scores " + ab["NeuroTrans-Net (full)"][1].replace(" \u00b1 ", "\u00b1") + " AUPRC; each row shows the change from it.",
      ["Variant", "AUPRC", "\u0394 vs full", "Holm p"], rows, [1.2, 0.75, 0.65, 0.6], size=7)

h2("IV.  Earlier results: original repository and pilot")
body_p("This work started from a five-patient pipeline (chb01, 02, 03, 05 and 08) with patient-level splits. On unseen patients it reached a ROC-AUC of about 0.865, but its average precision was only 0.186 "
       "(random baseline 0.027) and its recall was about 28% at a 0.5 threshold (0\u201360% across folds). Its patient-specific recall of 84.5% is inflated by leakage, as the repository\u2019s own README notes. "
       "We then ran the same five patients with the seven models of this paper, using one validation patient (Table 4).")
table("Pilot (five patients) and full cohort (23 subjects), mean over patients.",
      ["Model", "Pilot AUROC", "Pilot AUPRC", "Full AUROC", "Full AUPRC"],
      [[short(r[0]), r[1], r[2], r[3], r[4]] for r in pilot_rows], [1.0, 0.55, 0.55, 0.55, 0.55], size=7)
body_p("In the pilot the 1-D CNN had the highest AUPRC, whereas on 23 subjects the random forest does. "
       "The pilot AUROC is higher, and the pilot AUPRC of TCN-BiGRU (0.092) is far below its full-cohort value, so a ranking based on five patients is unstable. "
       "Average precision cannot be compared with the repository, because the prevalences differ (0.027 against about 0.0043).")

h1("Discussion and Limitations")
h2("I.  What the results show")
body_p("When tested on new patients across all of CHB-MIT, no model reaches an AUPRC at which the false alarms would be acceptable. Patients differ from each other more than models do, and the more complex multi-expert network "
       "did not beat a 1-D CNN or a random forest on hand-crafted features. The pre-registered test is inconclusive, not negative: its interval is too wide to rule out a modest effect in either direction. "
       "When seizures are this rare, a headline AUROC (here {m:aurocneurotrans}\u2013{m:aurocrf}) makes a detector look more useful than it is {c:saito2015}. "
       "The ablations point the same way: two components that are supposed to help with new patients lowered AUPRC, and a plain mean of the experts matched the best variant. "
       "One possible reason is that an adversarial head with about 20 training domains and few seizures per domain adds a hard side task. We did not test this, so it is only a hypothesis.")
h2("II.  Comparison with published work")
body_p("Ahmad et al. {c:ahmad2026} report, for their gated variants under leave-one-patient-out, balanced accuracies of 96.1\u201397.3% (mean over iterations, depending on the CNN backbone). "
       "Our window-level balanced accuracy is {m:balaccrange}. These numbers cannot be compared. Their test windows come from a dataset that was artefact-filtered, ambiguity-filtered and balanced to 50% seizure windows, "
       "whereas ours keep all seizure-free hours at a mean prevalence of {m:prev}. We cannot say how much of the difference comes from the test-set construction, the cleaning or the models. Answering that would require running their pipeline under our protocol. "
       "Their finding that a confidence gate improves on plain fusion with a small neural network does not contradict ours: their gate is a confidence rule over frozen expert probabilities, evaluated on balanced data without a significance test, "
       "whereas we test a jointly trained soft gate against plain averaging on AUPRC at realistic prevalence.")
body_p("Ali et al. {c:ali2024} report a sensitivity of 75.34% (SD 32.86) and 4.79 false detections per hour for a random forest with subject-wise leave-one-out on 24 subjects, counting chb01 and chb21 as separate subjects; "
       "chb21 therefore stays in training when chb01 is tested. Chung et al. {c:chung2026} report a sensitivity of 80.1\u2013100% and 0.64\u20131.13 false alarms per hour for single-channel focal-onset segments; we could read only the abstract. "
       "Our event sensitivity is {m:evsensknn}\u2013{m:evsenssetcnbigru} at {m:fahtcnbigru}\u2013{m:fahsvm} false alarms per hour. These results are not directly comparable, because the subsets, scoring rules, thresholds and tasks differ. "
       "In particular, the shared chb01/chb21 identity in the leave-one-out of Ali et al. can leak patient information, which our protocol prevents. They also use a random forest, which fits our finding that a classical model is competitive.")
h2("III.  Limitations")
body_p("We did not tune any model, so each may be under- or over-regularised, and tuned baselines could widen or narrow the gaps. Thirteen chb12 seizures are not evaluated. The training sets are subsampled, "
       "so the probabilities are not calibrated and the thresholds may not match a clinical false-alarm limit. Thresholds come from two validation subjects, and a validation subject in one fold is a test subject in another, "
       "which makes tuning across folds slightly optimistic. Normalisation assumes the data are processed offline. CHB-MIT is a single-centre paediatric database with 23 subjects, so the results may not carry over to adults or other recording setups. "
       "With 23 subjects the tests cannot detect small effects, three seeds are few, and we chose the ablation comparisons after seeing the data. We did not investigate the six subjects with near-zero AUPRC. "
       "Finally, we read two of the cited studies (Chung et al. and Yang et al.) only as abstracts, so we use them only for what the abstracts state.")
h2("IV.  Future work")
body_p("The next steps are to tune each model using validation subjects only, to test the capacity hypothesis with a smaller network or stronger regularisation, and to find out why the learned gate does not beat a plain mean of the experts. "
       "It would also help to investigate the six failing subjects, to test on a larger external dataset, and to judge operating points against clinician-defined false-alarm limits.")

h1("Conclusion")
body_p("We tested seven detectors on all 23 CHB-MIT subjects with an analysis plan fixed beforehand. The multi-expert network showed no demonstrated gain over a 1-D CNN (mean AUPRC difference {m:primdiff}, 95% CI [{m:primlo}, {m:primhi}]). "
       "Exploratory ablations suggest that its adversarial head and learned gate lower AUPRC. Precision and false-alarm rates are still far from what clinical use needs, and patients differ more than models do. "
       "We claim neither a new architecture nor better generalisation. Anyone claiming that deep or multi-branch models generalise better should compare against a tuned feature-based baseline under the same protocol.")

h1("References")
REF_ANCHOR = len(list(body.iterchildren()))  # references are appended after all citations are known
for i, key in enumerate(CITED, start=1):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(9)   # template: one blank line between references
    p.add_run(f"[{i}] ")
    for txt, ital in ref_segments(key):
        r = p.add_run(txt)
        r.italic = ital

# --- balance the two columns on the last page (template asks for equal column lengths): continuous section break at the end
final_sect = body.find(qn("w:sectPr"))
bal = doc.add_paragraph(style="Normal")
bal.paragraph_format.space_after = Pt(0)
bal._p.get_or_add_pPr().append(copy.deepcopy(final_sect))

# --- final cleanups
# drop template images that are no longer used
from lxml import etree
xml = etree.tostring(doc.element).decode()
for rid, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith("/image") and f'"{rid}"' not in xml:
        del doc.part.rels[rid]
doc.core_properties.title = "Evaluating a Multi-Expert Seizure Detector on Unseen Patients: A Pre-Registered Study on CHB-MIT"
doc.core_properties.author = "Shaifali Verma; Shailendra Narayan Singh; Deepak Asrani"
doc.core_properties.comments = ""
doc.save(str(OUT))
print("references:", len(CITED), "| tables:", TABN[0], "| figures:", FIGN[0], "->", OUT)
