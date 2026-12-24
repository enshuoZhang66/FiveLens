from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

FIVE = Path(__file__).resolve().parents[2]
ROOT = FIVE.parent
FIG = Path(__file__).resolve().parent

DARK = RGBColor(0x44, 0x54, 0x37)
TEXT = RGBColor(0x33, 0x33, 0x33)
GRAY = RGBColor(0x70, 0x70, 0x70)
GOLD = RGBColor(0xB8, 0x86, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_run_font(run, size=10.5, bold=False, color=TEXT, east="宋体", latin="Times New Roman", italic=False):
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    run.font.name = latin
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), east)
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)


def add_page_field(p):
    run = p.add_run()
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "1"
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, t, end):
        run._r.append(el)
    set_run_font(run, size=8, color=GRAY)


def add_bottom_border(p, color="D9D9D9", sz="6"):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    el = OxmlElement("w:bottom")
    el.set(qn("w:val"), "single"); el.set(qn("w:sz"), sz)
    el.set(qn("w:space"), "6"); el.set(qn("w:color"), color)
    pBdr.append(el); pPr.append(pBdr)


def shade_paragraph(p, fill):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def add_left_border(p, color="445437", sz="20"):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    el = OxmlElement("w:left")
    el.set(qn("w:val"), "single"); el.set(qn("w:sz"), sz)
    el.set(qn("w:space"), "8"); el.set(qn("w:color"), color)
    pBdr.append(el); pPr.append(pBdr)


def configure_document(doc, header_text):
    sec = doc.sections[0]
    sec.page_width = Cm(21); sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.25); sec.bottom_margin = Cm(2.05)
    sec.left_margin = Cm(2.7); sec.right_margin = Cm(2.7)
    sec.header_distance = Cm(1.2); sec.footer_distance = Cm(1.2)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.4)
    normal.font.color.rgb = TEXT
    rPr = normal._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "宋体")
    for name, size, before, after in (("Heading 1", 14.5, 15, 7), ("Heading 2", 11.1, 10, 4), ("Heading 3", 10.5, 8, 3)):
        st = doc.styles[name]
        st.font.name = "微软雅黑"; st.font.size = Pt(size); st.font.bold = True; st.font.color.rgb = DARK
        st._element.get_or_add_rPr()
        rf = st._element.rPr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); st._element.rPr.append(rf)
        rf.set(qn("w:eastAsia"), "微软雅黑"); rf.set(qn("w:ascii"), "微软雅黑"); rf.set(qn("w:hAnsi"), "微软雅黑")
        st.paragraph_format.space_before = Pt(before); st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
    hp = sec.header.paragraphs[0]
    hp.text = ""; hp.alignment = WD_ALIGN_PARAGRAPH.CENTER; hp.paragraph_format.space_after = Pt(0)
    r = hp.add_run(header_text)
    set_run_font(r, size=8.2, color=GRAY, east="微软雅黑", latin="微软雅黑")
    add_bottom_border(hp)
    fp = sec.footer.paragraphs[0]
    fp.text = ""; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER; fp.paragraph_format.space_before = Pt(0)
    r = fp.add_run("— "); set_run_font(r, size=8, color=GRAY)
    add_page_field(fp)
    r = fp.add_run(" —"); set_run_font(r, size=8, color=GRAY)


def add_title(doc, title, subtitle, meta):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(title); set_run_font(r, size=22, bold=True, color=DARK, east="微软雅黑", latin="微软雅黑")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(subtitle); set_run_font(r, size=12, color=RGBColor(0x55, 0x55, 0x55), east="微软雅黑", latin="微软雅黑")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(meta); set_run_font(r, size=9.1, color=GRAY, east="微软雅黑", latin="微软雅黑")
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(9)
    p.paragraph_format.first_line_indent = Cm(0)
    pPr = p._p.get_or_add_pPr(); pBdr = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "18"); b.set(qn("w:space"), "6"); b.set(qn("w:color"), "FFCC00")
    pBdr.append(b); pPr.append(pBdr)


def add_body(doc, segments="", size=10.4, first=True, after=5, line=1.42, keep=False,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, color=TEXT, before=0, font_east="宋体", font_latin="Times New Roman"):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line; p.paragraph_format.alignment = align
    p.paragraph_format.first_line_indent = Cm(0.74) if first else Cm(0)
    p.paragraph_format.keep_together = keep
    if isinstance(segments, str):
        segments = [segments]
    for seg in segments:
        if isinstance(seg, str):
            txt, bold = seg, False
        else:
            txt, bold = seg
        r = p.add_run(txt); set_run_font(r, size=size, bold=bold, color=DARK if bold else color, east=font_east, latin=font_latin)
    return p


def add_callout(doc, label, text, fill="F4F7EF", border="445437"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(5); pf.space_after = Pt(8); pf.line_spacing = 1.32
    pf.first_line_indent = Cm(0); pf.left_indent = Cm(0.18); pf.right_indent = Cm(0.1)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    shade_paragraph(p, fill); add_left_border(p, color=border)
    if label:
        r = p.add_run(label + "　"); set_run_font(r, size=9.4, bold=True, color=DARK, east="微软雅黑", latin="微软雅黑")
    r = p.add_run(text); set_run_font(r, size=9.4, color=TEXT)
    return p


def add_table_caption(doc, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True; p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(text); set_run_font(r, size=9.3, bold=True, color=DARK, east="微软雅黑", latin="微软雅黑")


def add_source(doc, text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(text); set_run_font(r, size=8.4, color=GRAY)


def set_cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_bottom(cell, color="DFE4D8"):
    tcPr = cell._tc.get_or_add_tcPr(); borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders"); tcPr.append(borders)
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:space"), "0"); b.set(qn("w:color"), color)
    borders.append(b)


def set_cell_margins(cell):
    tcPr = cell._tc.get_or_add_tcPr(); tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar"); tcPr.append(tcMar)
    for side, val in (("top", 65), ("bottom", 65), ("start", 95), ("end", 95)):
        el = OxmlElement(f"w:{side}"); el.set(qn("w:w"), str(val)); el.set(qn("w:type"), "dxa"); tcMar.append(el)


def add_table(doc, rows, widths, font_size=9.1, header_size=9.2, first_col_bold=True, body_h=0.72):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Normal Table"; table.alignment = WD_TABLE_ALIGNMENT.CENTER; table.autofit = False
    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
    for i, vals in enumerate(rows):
        row = table.rows[i]; trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit"); trPr.append(cant)
        if i == 0:
            hdr = OxmlElement("w:tblHeader"); trPr.append(hdr)
        row.height = Cm(0.63 if i == 0 else body_h)
        for j, val in enumerate(vals):
            cell = table.cell(i, j); cell.width = Cm(widths[j]); set_cell_margins(cell)
            set_cell_bottom(cell, color="FFFFFF" if i == 0 else "DFE4D8")
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER; cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0; p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = (i < len(rows) - 1)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            if i == 0:
                set_cell_shading(cell, "445437"); set_run_font(r, size=header_size, bold=True, color=WHITE, east="微软雅黑", latin="微软雅黑")
            else:
                set_cell_shading(cell, "FFFFFF" if i % 2 else "F6F8F3")
                bold = first_col_bold and j == 0
                set_run_font(r, size=font_size, bold=bold, color=DARK if bold else TEXT)
    return table


def add_figure(doc, path, width_cm, caption):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.first_line_indent = Cm(0); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0); p2.paragraph_format.space_after = Pt(8)
    p2.paragraph_format.first_line_indent = Cm(0)
    r = p2.add_run(caption); set_run_font(r, size=8.8, color=GRAY, east="微软雅黑", latin="微软雅黑")


def add_code_block(doc, text):
    table = doc.add_table(rows=1, cols=1); table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0); cell.text = ""
    set_cell_shading(cell, "F5F5F5")
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.05; p.paragraph_format.first_line_indent = Cm(0)
    for i, line in enumerate(text.splitlines()):
        if i:
            p = cell.add_paragraph()
            p.paragraph_format.line_spacing = 1.05; p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0)
        r = p.add_run(line)
        set_run_font(r, size=8.4, color=TEXT, east="Consolas", latin="Consolas")


def pct(value):
    return f"{value * 100:.2f}%"


def build_process_report():
    doc = Document()
    doc.core_properties.title = "FiveLens 组员 C 实验流程解释报告"
    doc.core_properties.author = "组员 C"
    configure_document(doc, "机器学习课程项目｜FiveLens｜组员 C 实验流程解释")
    add_title(doc, "FiveLens 组员 C 实验流程解释报告",
              "对抗鲁棒性与自然退化：同轮数干净对照、7/20 步 PGD 与自然退化",
              "机器学习课程项目｜FiveLens｜组员 C｜2026 年 12 月")

    add_callout(doc, "报告定位",
                "本报告说明组员 C 在 FiveLens 框架中需要完成什么、我具体改了哪些代码、如何运行实验、得到了什么结果、哪些结果能支持课程报告。仓库没有单独的“课程报告模板”；其中 RESULTS.md 是实测报告，runs/classroom/index.html 是交互实验结果。C 的课程报告章节另见《组员C_课程报告部分.docx》，本报告侧重流程、复现和工程边界。")

    doc.add_heading("一、仓库里组员 C 的任务", level=1)
    add_body(doc, "仓库 README 的“组员从这里开始”把 C 指向 lab/robust.py，建议首轮实验是：增加同轮数的干净训练对照，并比较不同扰动预算。TEAM.md 的 C 节给出了更完整的验收要求：检查原始像素在 [0,1]、扰动后再归一化，固定学生权重和随机种子，比较 FGSM/PGD 在多个预算下的曲线，追加 12 或 20 步，训练最大扰动固定为 4/255，并做自然退化对照。表 1 把这些要求与本次完成情况对齐。")
    add_table_caption(doc, "表 1  组员 C 的任务与本次完成情况")
    add_table(doc, [
        ["仓库要求", "具体含义", "本次完成情况"],
        ["增加同轮数干净训练对照", "KD 学生再训练 4 轮，但只用干净样本；用来区分“额外训练轮数”和“对抗项”", "新增 CleanFT；与 AT 同初始化、同轮数、同优化器和干净损失项"],
        ["比较不同扰动预算", "在多个 ε 下分别测 FGSM 和 PGD", "ε = 1, 2, 4, 8 /255"],
        ["追加 PGD 步数", "基准为 7 步，需要检验 12 或 20 步是否改变结论", "完成 PGD-7 和 PGD-20 两组；结论是排序不变"],
        ["固定学生权重与种子", "同一组学生分别由各模型独立生成扰动", "KD/CleanFT/AT 使用同一初始学生与随机种子 42"],
        ["验证像素范围", "先加扰动、后做学生内部归一化；检查最大像素偏差", "全部测试通过；实际最大 ℓ∞ 偏差为 8/255（0.03137）"],
        ["自然退化对照", "同一批测试图做灰度、模糊、变暗", "shift.py 的 --students-only 模式完成三种退化"],
        ["验收文件", "robust.pt、hardened.pt、预算/自然退化结果", "全部生成；额外保存 cleanft.pt 和 clean_history"],
    ], [5.0, 6.8, 4.0], font_size=8.7, header_size=9.0, body_h=0.86)

    add_callout(doc, "基准里缺什么",
                "原 runs/classroom 的 C 结果只有 KD 与 AT，训练为 4 轮，测试为 7 步 PGD，预算为 2、4、8/255；RESULTS.md 自己也写明“AT 有额外训练轮数，尚未加入等轮数的纯干净继续训练控制组”。因此这三个缺口正是 C 需要补的：同轮数干净对照、1/255 预算、20 步 PGD。")

    doc.add_heading("二、实验协议", level=1)
    add_body(doc, "实验完全复用 runs/classroom 的 16-shot 六类闭集数据与特征缓存。每次只使用本地的学生模型与标签，不重新训练教师，也不改动原基准目录。主测试集为 288 张已知类图片，每类 48 张；验证集 120 张用于选检查点；这些集合和 CLIP 特征都来自原基准。")
    add_body(doc, "三个受测模型的差别只在“追加的 4 轮训练”这一步：")
    add_table_caption(doc, "表 2  三个学生模型的定义")
    add_table(doc, [
        ["模型", "训练方式", "用途"],
        ["KD", "原基准的蒸馏学生，不再训练", "干净起点与无额外训练基线"],
        ["CleanFT", "从 KD 学生出发，再训练 4 轮；只用干净图像、教师软标签与支持集标签，去掉对抗项", "同轮数干净对照；判断额外轮数本身的作用"],
        ["AT", "从 KD 学生出发，再训练 4 轮；保留干净损失，并加入 3 步 PGD 对抗损失", "本组 C 的对抗训练组"],
    ], [2.2, 9.2, 4.4], font_size=9.0, header_size=9.1, body_h=0.78)
    add_body(doc, "训练扰动固定为 4/255，3 步 PGD；所有学生都在 4 轮后按验证集选择检查点：AT 用“干净 + 验证集 FGSM”之和，CleanFT 用验证集干净准确率，KD 不选。每批由 16 张支持集和 64 张蒸馏池组成，优化器为 AdamW，学习率 4×10⁻⁴。AT 在干净损失（支持集真标签交叉熵 + 教师软分布 KL）之外，再加入被攻击样本的交叉熵；CleanFT 只去掉这一项。评测时每个模型独立生成扰动，PGD 使用随机起点，FGSM 一步走完；损失的约束都是原始像素域的 ℓ∞ 球。")
    add_body(doc, "评价指标包括：干净准确率、各 ε 下的鲁棒准确率、原本干净正确的样本中被翻转的比例（drop），以及实际最大绝对像素变化（linf）。报告中的“提升”默认是百分点，分母都是 288 张测试图。检查点与配置都只在验证集上选；测试集只用于最后的报告，没有据此回调超参数。")

    doc.add_heading("三、代码改动", level=1)
    add_body(doc, "改动集中在三个文件，原 runs/classroom 不动。为了让新的 CleanFT 不改变旧 C 的默认行为，干净对照由配置项 clean_control 控制，默认关闭。")
    add_table_caption(doc, "表 3  为完成 C 实验所做的代码改动")
    add_table(doc, [
        ["文件", "改动", "目的"],
        ["lab/robust.py", "harden() 增加 adversarial 开关；clean_control=true 时训练并保存 cleanft.pt；robust.pt 增加 CleanFT 与 clean_history；AT 与 CleanFT 训练前都重设为同一随机起点", "隔离对抗项；保证 AT 与 CleanFT 从相同的初始状态出发"],
        ["fork.py", "C 的参数白名单加入 clean_control", "用现有 fork 流程生成可复现配置，不手改 JSON"],
        ["shift.py", "增加 --students-only；延迟导入依赖 CLIP tokenizer 的 lab.data；存在 cleanft.pt 时一并评测", "没有 CLIP 权重也能完成本地学生的自然退化对照"],
    ], [3.6, 8.2, 3.8], font_size=8.7, header_size=9.0, body_h=1.15)
    add_body(doc, "为什么要在两个分支训练前重置随机种子：CleanFT 和 AT 必须从同一个 KD 学生、尽可能相同的训练条件下比较。实验最初发现 AT 训练前若先跑 CleanFT，会消耗随机数并改变 AT 的随机起点，导致 AT 的干净准确率从基准的 68.40% 漂移到 65.97%。修正后，AT 的干净准确率恢复为 68.40%，与 KD 一致；这也说明“同轮数”不只是训练轮数相同，还要把随机起点和随机性控制住。")
    add_body(doc, "仓库自带单元/集成测试在本次环境中执行：11 项中 10 项通过，1 项 test_teacher 因缺 CLIP 权重被跳过。说明 C 的代码改动没有破坏已有接口、特征一致性、学生载入和像素约束测试。")

    doc.add_heading("四、实际执行流程", level=1)
    add_body(doc, "所有命令均在 FiveLens 根目录执行；使用 Python 3.11.5、PyTorch 2.16.0+cpu、4 线程 CPU。仓库在 README 中验证的是 Python 3.10.11 + PyTorch 2.5.1，因此版本不完全相同；主要结论和基线一致，但绝对数值可能有一个样本量级的差异。")
    add_code_block(doc, "python fork.py C runs/c7_control pgd=7 \"eps=[1,2,4,8]\" clean_control=true\npython run.py C --out runs/c7_control --config runs/c7_control/config.json --threads 4 --device cpu\n\npython fork.py C runs/c20_control pgd=20 \"eps=[1,2,4,8]\" clean_control=true\npython run.py C --out runs/c20_control --config runs/c20_control/config.json --threads 4 --device cpu\n\npython shift.py --out runs/c20_control --students-only\npython experiments/C/analyze_c.py")
    add_body(doc, "两组配置只有 PGD 测试步数不同，其他数据、种子、训练轮数和攻击预算完全相同。fork 只复制必要上游文件，C 阶段的输出落在新目录；没有覆盖 runs/classroom。实验耗时：c7_control 的 C 阶段 92.018 秒，c20_control 的 C 阶段 140.625 秒，均包含训练与评测。")
    add_body(doc, "流程结束后，runs/c7_control 和 runs/c20_control 都包含 robust.pt、hardened.pt、cleanft.pt、manifest.json 等文件；c20_control 还多了 shift.csv。analyze_c.py 把两组数据汇总为 CSV、JSON 和图，写到 experiments/C。")

    doc.add_heading("五、实验发现", level=1)
    doc.add_heading("5.1 同轮数干净对照：四轮干净训练不产生鲁棒性", level=2)
    add_body(doc, "表 4 是 288 张测试图的结果。AT 的 PGD-20 鲁棒准确率为 23.96%，KD 为 7.64%，CleanFT 为 7.29%。AT 对 KD 的增益是 16.32 个百分点，配对 bootstrap 的 95% 区间为 [12.15, 20.49]；同轮数 CleanFT 对 KD 的差异是 -0.35 个百分点，区间 [-2.08, 1.39]。")
    add_table_caption(doc, "表 4  干净对照与 ε=4/255 的主要结果")
    add_table(doc, [
        ["模型", "干净", "FGSM 4/255", "PGD-7 4/255", "PGD-20 4/255"],
        ["KD", "68.40%", "14.93%", "8.68%", "7.64%"],
        ["CleanFT", "68.75%", "13.89%", "8.33%", "7.29%"],
        ["AT", "68.40%", "31.60%", "25.35%", "23.96%"],
    ], [3.2, 3.1, 3.1, 3.1, 3.1], font_size=9.4, header_size=9.4, body_h=0.68)
    add_source(doc, "数据来源：experiments/C/control_compare.csv；测试集 288 张，每类 48 张，种子 42。")
    add_figure(doc, FIG / "fig_clean_control.png", 14.6,
               "图 1  同轮数干净对照。左：干净准确率；右：PGD-20，ε=4/255。额外四轮干净训练没有带来鲁棒性。")
    add_body(doc, "CleanFT 的干净准确率 68.75% 略高于 KD 的 68.40%，说明多训练四轮对干净准确率并非完全无用；但它的 PGD-20 只有 7.29%，甚至略低于 KD。AT 的干净准确率仍为 68.40%，并没有因为加入对抗项再额外损失一个明显的大数。也就是说，在这个配置下，AT 的鲁棒性增益确实来自对抗项，而不是“多训练了四轮”。")
    add_body(doc, "AT 对干净样本仍有很大破坏：288 张中原本干净正确的 197 张，在 PGD-20、4/255 下有 128 张被翻转，翻转率为 64.97%；KD 的翻转率为 88.83%，CleanFT 为 89.39%。AT 确实降低了翻转率，但离“可靠”仍有距离。")

    doc.add_heading("5.2 预算和攻击步数", level=2)
    add_body(doc, "表 5 给出四个扰动预算下的 PGD-20 结果。AT 在所有预算下都高于 KD，但在 8/255 下也只有 4.17%，不能把 4/255 的增益外推成“抗任意攻击”。")
    add_table_caption(doc, "表 5  不同预算下的 PGD-20 准确率")
    add_table(doc, [
        ["模型", "1/255", "2/255", "4/255", "8/255"],
        ["KD", "52.43%", "30.21%", "7.64%", "1.04%"],
        ["CleanFT", "47.57%", "29.17%", "7.29%", "1.04%"],
        ["AT", "54.86%", "44.10%", "23.96%", "4.17%"],
    ], [3.4, 3.05, 3.05, 3.05, 3.05], font_size=9.4, header_size=9.4, body_h=0.68)
    add_source(doc, "数据来源：experiments/C/metrics.csv；AT 的训练预算固定为 4/255。")
    add_figure(doc, FIG / "fig_robustness_curves.png", 15.3,
               "图 2  PGD-20 与 FGSM 的预算曲线。PGD 比 FGSM 更强，但 AT 的增益在中等预算更明显。")
    add_body(doc, "比较 7 步和 20 步：1/255 下三种模型的 PGD 差异不超过 0.35 个百分点；2/255 下不超过 1.04；4/255 下为 1.04–1.39；8/255 下差异为 0。7 步会把 4/255 的 AT 准确率从 23.96% 高估到 25.35%，但不会改变“AT > KD ≈ CleanFT”的排序。因此 7 步适合快速筛查，正式报告最好用 20 步。")
    add_body(doc, "FGSM 和 PGD 的差别同样明显。以 4/255 为例，AT 的 FGSM 准确率为 31.60%，PGD-20 为 23.96%；KD 分别为 14.93% 和 7.64%。一步 FGSM 足以看出 AT 有效，但 PGD 会进一步压低绝对准确率，因此不能只报 FGSM。")

    doc.add_heading("5.3 自然退化", level=2)
    add_body(doc, "用 shift.py 的 --students-only 在同一批 288 张测试图上做灰度、模糊（5×5 均值）和变暗（×0.4）。结果见表 6。")
    add_table_caption(doc, "表 6  自然退化下的测试准确率")
    add_table(doc, [
        ["模型", "干净", "灰度", "模糊", "变暗"],
        ["KD", "68.40%", "64.24%", "41.32%", "41.67%"],
        ["CleanFT", "68.75%", "64.24%", "41.67%", "35.76%"],
        ["AT", "68.40%", "62.50%", "44.10%", "28.47%"],
    ], [3.4, 3.05, 3.05, 3.05, 3.05], font_size=9.4, header_size=9.4, body_h=0.68)
    add_source(doc, "数据来源：runs/c20_control/shift.csv（学生部分）；干净列用于对照。")
    add_figure(doc, FIG / "fig_natural.png", 13.8,
               "图 3  自然退化。AT 在模糊上略好，但在变暗上明显更差。")
    add_body(doc, "AT 的模糊准确率 44.10%，比 KD 的 41.32% 高 2.78 个百分点；但灰度降到 62.50%（低于 KD 的 64.24%），变暗只有 28.47%（低于 KD 的 41.67%，差 13.19 个百分点）。特别要注意，CleanFT 的变暗准确率也只有 35.76%，说明“额外四轮干净训练”本身就会造成 5.90 个百分点的下降；对抗项又在这个基础上再造成 7.29 个百分点的下降。因此不能把自然退化全部归因于对抗训练，也不能指望对抗训练自动迁移到光照变化。")
    add_body(doc, "对抗训练学到的是 4/255 的 ℓ∞ 扰动方向，不是光照、模糊或亮度偏移。C 的结果支持“模糊场景下 AT 可能略有帮助”，但不支持“AT 提升了所有自然退化”。")

    doc.add_heading("六、失败例、类间差异和边界", level=1)
    add_body(doc, "AT 在 PGD-20、4/255 下仍有大量错误。以 CIFAR-10 测试索引 9044 为例：干净预测为“鸟”，置信度 87.26%；攻击后预测为“猫”。它不是低置信度样本，而是干净侧的高置信度样本被翻转，所以干净的 softmax 置信度不能替代鲁棒性评估。")
    add_body(doc, "逐类看，AT 在 PGD-20、4/255 下对六类都有提升，但类别之间并不均衡：飞机 52.08%、汽车 27.08%、鸟 12.50%、猫 8.33%、狗 16.67%、卡车 27.08%。整体平均 23.96% 隐藏了鸟和猫的低鲁棒性。另一方面，AT 的干净准确率虽然与 KD 相同，逐类并非完全相同：飞机从 89.58% 降到 83.33%，汽车从 66.67% 升到 70.83%，说明总体准确率抵消了类间变化。")
    add_body(doc, "本实验的边界：")
    add_body(doc, "（1）测试集是仓库的 288 张已知图，每类 48 张；没有使用完整 CIFAR-10 测试集，样本量不足以支持总体保证。")
    add_body(doc, "（2）只跑了一个种子 42，没有做多种子重复；配对 bootstrap 只刻画测试样本抽样，不刻画训练随机性。")
    add_body(doc, "（3）训练预算只有 4 轮；AT 的验证集干净准确率在四轮中反而下降，最后按“验证集干净+FGSM”选到第 4 轮，说明这里的选择规则和样本量都还会影响结果。")
    add_body(doc, "（4）攻击只覆盖 ℓ∞ 的 FGSM/PGD；没有 AutoAttack、其他范数或自适应攻击，不能作为部署鲁棒性保证。")
    add_body(doc, "（5）没有重新训练教师；自然退化只评测本地学生。CLIP 模板/CoOp 的自然退化在仓库原有 shift.csv 中，不在本次运行范围。")
    add_body(doc, "（6）本机没有 CLIP 权重，test_teacher 被跳过；C 的流程使用缓存 features 和本地学生，所以主实验不受影响。")

    doc.add_heading("七、交付物与复现", level=1)
    add_body(doc, "C 的交付文件分为代码、运行输出、汇总分析和报告四层。")
    add_table_caption(doc, "表 7  组员 C 的主要文件和用途")
    add_table(doc, [
        ["路径", "内容"],
        ["lab/robust.py", "C 模块；clean_control、cleanft.pt、clean_history"],
        ["fork.py", "C 参数白名单加入 clean_control"],
        ["shift.py", "自然退化的 --students-only 模式和 cleanft 评测"],
        ["runs/c7_control", "7 步 PGD 的完整输出与配置"],
        ["runs/c20_control", "20 步 PGD 的完整输出、自然退化 shift.csv"],
        ["experiments/C/metrics.csv", "长表：模型×步数×攻击×预算"],
        ["experiments/C/summary.json", "机器可读汇总、配对区间、失败例"],
        ["experiments/C/fig_*.png", "课程报告用图"],
        ["experiments/C/README.md", "复现说明与实验记录"],
    ], [5.3, 10.3], font_size=8.9, header_size=9.1, body_h=0.64)
    add_body(doc, "复现的最短路径是在 FiveLens 根目录执行：先跑 tests，再按第四节的 c7/c20 命令建立两组 fork，最后运行 shift.py 与 analyze_c.py。任何新的配置都应使用新的 runs 子目录，不要覆盖 runs/classroom。")
    add_body(doc, "GitHub 提交建议：从主仓库 fork 后建立 c/robustness 分支，提交 lab/robust.py、fork.py、shift.py、experiments/C，并在 PR 描述中写清：新增同轮数干净对照；补 1/255 和 20 步；AT 的 4/255 增益不是多训练四轮带来的；自然退化与鲁棒性不能互相替代。当前环境没有 git/gh 凭证，所以本次只完成本地改动和实验，没有创建 PR。")

    doc.add_heading("资料来源", level=1)
    add_body(doc, "FiveLens 仓库：https://github.com/enshuoZhang66/FiveLens；本地路径：课程项目/FiveLens。重点阅读：README.md、TEAM.md、RESULTS.md、lab/robust.py、shift.py、fork.py 和 tests/test_lab.py。", first=False, size=9.2)
    doc.save(ROOT / "组员C_实验流程解释报告.docx")
    print("saved", ROOT / "组员C_实验流程解释报告.docx")


def build_course_section():
    doc = Document()
    doc.core_properties.title = "FiveLens 课程报告·组员C部分"
    doc.core_properties.author = "组员 C"
    configure_document(doc, "机器学习课程项目｜FiveLens｜组员 C 课程报告部分")
    add_title(doc, "FiveLens 课程报告 · 组员 C 部分", "4　对抗鲁棒性与自然退化",
              "可直接并入 RESULTS.md 第 4 节｜数据与脚本见 experiments/C")
    add_callout(doc, "并入说明",
                "仓库没有单独的课程报告模板；RESULTS.md 是项目的实测报告，runs/classroom/index.html 是交互式结果页。以下内容按 RESULTS.md 的“鲁棒性与自然退化”结构写成，可直接替换或扩展其第 4 节。文本中的数字来自本次 c7_control/c20_control 实验，而不是直接复制基准表。")

    doc.add_heading("4.1　问题", level=1)
    add_body(doc, "主实验的 KD 学生在 288 张已知类测试图上干净准确率为 68.40%，但这不是它在扰动下的表现。组员 C 要回答两个问题：第一，KD 学生对 FGSM/PGD 的敏感度如何；第二，AT 的鲁棒性提升是否只是“多训练了四轮”，以及它是否会迁移到自然退化。原基准的 AT 多训练了 4 轮，却没有同轮数纯干净对照，因此不能把鲁棒性增益全部归因于对抗项。")

    doc.add_heading("4.2　实验设计", level=1)
    add_body(doc, "实验沿用仓库的 16-shot、六类闭集划分：支持集 96 张、验证集 120 张、校准集 144 张、蒸馏池 1,440 张、已知测试 288 张。所有结果都在原始像素域 [0,1] 上先加扰动，再由 Pocket 学生内部的归一化层处理；测试集从官方 CIFAR-10 测试集中抽取，每类 48 张。")
    add_table_caption(doc, "表 4-1  三个受测学生的定义")
    add_table(doc, [
        ["模型", "训练方式", "作用"],
        ["KD", "原基准蒸馏学生，不追加训练", "干净起点"],
        ["CleanFT", "从 KD 学生出发再训练 4 轮；只用干净图像与教师软标签，删除对抗项", "同轮数纯干净对照"],
        ["AT", "从同一 KD 学生出发再训练 4 轮；保留干净损失，加入 3 步 PGD 对抗损失", "加入对抗项的实验组"],
    ], [2.1, 9.4, 4.1], font_size=9.0, header_size=9.1, body_h=0.78)
    add_body(doc, "训练扰动固定为 4/255；每批 16 张支持集加 64 张蒸馏池，AdamW 学习率 4×10⁻⁴，训练 4 轮。CleanFT 保留支持集真标签交叉熵与教师软分布 KL，只删除被攻击样本的交叉熵；AT 保留这三项。评测使用 FGSM 与 PGD，预算为 1、2、4、8/255，PGD 分别跑 7 步和 20 步。每个模型独立生成扰动，PGD 使用随机起点。选检查点时只使用验证集：AT 用验证集干净准确率与 FGSM 准确率之和，CleanFT 用验证集干净准确率，KD 不追训。所有模型共用随机种子 42、同一初始学生和同一优化器；测试集只用于最终报告，没有用于回调超参数或检查点。")

    doc.add_heading("4.3　结果", level=1)
    doc.add_heading("4.3.1　同轮数干净对照", level=2)
    add_body(doc, "表 4-2 给出 288 张测试图上的结果。AT 的 PGD-20、4/255 准确率为 23.96%，KD 为 7.64%，同轮数 CleanFT 为 7.29%。AT 相对 KD 提升 16.32 个百分点，配对 bootstrap 95% 区间 [12.15, 20.49]；CleanFT 相对 KD 为 -0.35 个百分点，区间 [-2.08, 1.39]。")
    add_table_caption(doc, "表 4-2  干净对照与 ε=4/255 的结果")
    add_table(doc, [
        ["模型", "干净", "FGSM 4/255", "PGD-7 4/255", "PGD-20 4/255"],
        ["KD", "68.40%", "14.93%", "8.68%", "7.64%"],
        ["CleanFT", "68.75%", "13.89%", "8.33%", "7.29%"],
        ["AT", "68.40%", "31.60%", "25.35%", "23.96%"],
    ], [3.2, 3.1, 3.1, 3.1, 3.1], font_size=9.5, header_size=9.4, body_h=0.68)
    add_source(doc, "数据来源：experiments/C/control_compare.csv；288 张已知类图，种子 42。")
    add_figure(doc, FIG / "fig_clean_control.png", 14.4,
               "图 4-1  同轮数干净对照。左：干净准确率；右：PGD-20，ε=4/255。")
    add_body(doc, "CleanFT 干净准确率 68.75% 略高于 KD，但 PGD-20 只有 7.29%，说明额外四轮干净训练本身并没有带来鲁棒性。AT 的干净准确率与 KD 同为 68.40%，而 PGD-20 升至 23.96%，这支持把鲁棒性增益归因于对抗项。")
    add_body(doc, "同时，AT 仍有大量样本被翻转：其干净正确的 197 张图中，PGD-20、4/255 下有 128 张被翻转，翻转率 64.97%；KD 为 88.83%，CleanFT 为 89.39%。AT 降低了翻转率，但没有消除脆弱性。")

    doc.add_heading("4.3.2　预算与 PGD 步数", level=2)
    add_body(doc, "表 4-3 给出四个预算下的 PGD-20 结果。AT 在 1–8/255 的所有预算上都优于 KD，但 8/255 下只有 4.17%，不能把训练预算 4/255 上的结果解释成通用鲁棒性。")
    add_table_caption(doc, "表 4-3  不同扰动预算下的 PGD-20 准确率")
    add_table(doc, [
        ["模型", "1/255", "2/255", "4/255", "8/255"],
        ["KD", "52.43%", "30.21%", "7.64%", "1.04%"],
        ["CleanFT", "47.57%", "29.17%", "7.29%", "1.04%"],
        ["AT", "54.86%", "44.10%", "23.96%", "4.17%"],
    ], [3.4, 3.05, 3.05, 3.05, 3.05], font_size=9.5, header_size=9.4, body_h=0.68)
    add_source(doc, "数据来源：experiments/C/metrics.csv。")
    add_figure(doc, FIG / "fig_robustness_curves.png", 15.3,
               "图 4-2  扰动预算曲线。PGD 强于 FGSM；AT 的收益在中等预算更明显。")
    add_body(doc, "7 步与 20 步的差异在 4/255 下最大：AT 从 25.35% 降到 23.96%，KD 从 8.68% 降到 7.64%，CleanFT 从 8.33% 降到 7.29%。1/255 下差异不超过 0.35 个百分点，8/255 下差异为 0。步数不改变三种模型的排序，但 7 步会略微高估中等预算的绝对鲁棒性。")
    add_body(doc, "FGSM 与 PGD 的差异也值得报告：AT 在 4/255 的 FGSM 下为 31.60%，PGD-20 下为 23.96%；KD 分别为 14.93% 与 7.64%。只看 FGSM 会高估实际鲁棒性。")

    doc.add_heading("4.3.3　自然退化", level=2)
    add_body(doc, "对同一批 288 张测试图做灰度、5×5 均值模糊和 ×0.4 变暗，结果见表 4-4。")
    add_table_caption(doc, "表 4-4  自然退化下的测试准确率")
    add_table(doc, [
        ["模型", "干净", "灰度", "模糊", "变暗"],
        ["KD", "68.40%", "64.24%", "41.32%", "41.67%"],
        ["CleanFT", "68.75%", "64.24%", "41.67%", "35.76%"],
        ["AT", "68.40%", "62.50%", "44.10%", "28.47%"],
    ], [3.4, 3.05, 3.05, 3.05, 3.05], font_size=9.5, header_size=9.4, body_h=0.68)
    add_source(doc, "数据来源：runs/c20_control/shift.csv（学生部分）。")
    add_figure(doc, FIG / "fig_natural.png", 13.8,
               "图 4-3  自然退化。AT 在模糊上略好，但在变暗上明显更差。")
    add_body(doc, "AT 在模糊上比 KD 高 2.78 个百分点，但在灰度上低 1.74，在变暗上低 13.19。CleanFT 的变暗准确率也只有 35.76%，说明额外四轮干净训练本身已造成 5.90 个百分点的下降；对抗项在此基础上再造成 7.29 个百分点的下降。对抗训练学到的 4/255 ℓ∞ 方向不能自动迁移到光照或模糊退化。")

    doc.add_heading("4.4　失败例与讨论", level=1)
    add_body(doc, "AT 在 PGD-20、4/255 下仍有典型失败。CIFAR-10 测试索引 9044 的样本干净预测为“鸟”，置信度 87.26%，攻击后预测为“猫”。高置信度不能替代鲁棒性：模型在干净侧很自信，只要输入向最坏方向挪动一点，判断就会改变。")
    add_body(doc, "逐类看，AT 在 PGD-20、4/255 下对六类都有提升，但很不均衡：飞机 52.08%、汽车 27.08%、鸟 12.50%、猫 8.33%、狗 16.67%、卡车 27.08%。整体平均 23.96% 掩盖了鸟和猫的脆弱性。AT 的总体干净准确率虽与 KD 相同，类间却发生了重排：飞机从 89.58% 降到 83.33%，汽车从 66.67% 升到 70.83%。因此“干净准确率不变”不等于“模型行为不变”。")

    doc.add_heading("4.5　结论与局限", level=1)
    add_callout(doc, "本节结论",
                "在 16-shot 六类闭集上，AT 在干净准确率同为 68.40% 的条件下，将 PGD-20、4/255 的鲁棒准确率从 7.64% 提升到 23.96%；同轮数 CleanFT 仅 7.29%，说明增益来自对抗项而非额外训练轮数。AT 没有提升所有攻击预算与自然退化：8/255 下仅 4.17%，变暗下仅 28.47%。因此，AT 改善了针对训练预算的鲁棒性，但不能被表述为“可信”“通用鲁棒”或“自然退化鲁棒”。")
    add_body(doc, "局限包括：测试集只有 288 张已知图；只跑一个种子；训练只有 4 轮；只测 ℓ∞ 的 FGSM/PGD，未测 AutoAttack、其他范数和自适应攻击；自然退化只测本地学生；没有重新训练教师。配对区间只反映测试样本抽样，不反映训练随机性。后续若要形成部署结论，应增加独立测试集、多种子、更多攻击类型和目标设备延迟。", after=6)

    doc.save(ROOT / "组员C_课程报告部分.docx")
    print("saved", ROOT / "组员C_课程报告部分.docx")


if __name__ == "__main__":
    build_process_report()
    build_course_section()
