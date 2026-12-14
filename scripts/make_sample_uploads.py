# -*- coding: utf-8 -*-
"""生成用于答辩演示和浏览器端到端测试的样例上传文件（Excel / Word / PDF）。
数据来源：教材表 9.1 西瓜数据集 4.0 与 Iris 鸢尾花数据集。
运行方式：python scripts/make_sample_uploads.py
"""
from pathlib import Path                                  # 路径处理

import fitz                                               # PyMuPDF：绘制带边框表格的 PDF
import pandas as pd                                       # 表格数据处理
from docx import Document                                 # 生成 Word 表格
from docx.shared import Pt                                # 设置 Word 字号

ROOT = Path(__file__).resolve().parent.parent             # 项目根目录
OUT_DIR = ROOT / 'sample_uploads'                         # 样例输出目录
OUT_DIR.mkdir(exist_ok=True)                              # 不存在则创建


def make_excel(df: pd.DataFrame, path: Path, sheet_name: str = '数据') -> None:
    """将 DataFrame 导出为单工作表 Excel 文件。"""
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    print(f'已生成 Excel: {path.name}')


def make_word(df: pd.DataFrame, path: Path, title: str) -> None:
    """将 DataFrame 导出为带标题和表格的 Word 文档。"""
    doc = Document()
    doc.add_heading(title, level=1)
    table = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    table.style = 'Table Grid'
    for j, col in enumerate(df.columns):                  # 写入表头
        cell = table.cell(0, j)
        cell.text = str(col)
        cell.paragraphs[0].runs[0].font.size = Pt(10)
    for i, row in enumerate(df.itertuples(index=False)):  # 写入数据行
        for j, val in enumerate(row):
            text = f'{val:.3f}' if isinstance(val, float) else str(val)
            table.cell(i + 1, j).text = text
    doc.save(path)
    print(f'已生成 Word: {path.name}')


def make_pdf(df: pd.DataFrame, path: Path, title: str, max_rows: int = 30) -> None:
    """用 PyMuPDF 绘制带边框线的表格 PDF，便于 pdfplumber 精确提取。"""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)            # A4 纵向
    page.insert_font(fontname='china-s')                  # 使用内置简体中文字体，避免嵌入大体积字体文件
    page.insert_text((50, 45), title, fontname='china-s', fontsize=14)
    sub = df.head(max_rows).copy()
    for j, col in enumerate(sub.columns):
        sub[col] = [f'{v:.3f}' if isinstance(v, float) else str(v) for v in sub[col]]
    rows = [list(sub.columns)] + sub.values.tolist()
    col_w, row_h = 120, 20
    x0, y0 = 50, 65
    for i, row in enumerate(rows):                        # 逐行绘制单元格边框与文本
        y = y0 + i * row_h
        for j, val in enumerate(row):
            x = x0 + j * col_w
            page.draw_rect(fitz.Rect(x, y, x + col_w, y + row_h), color=(0, 0, 0), width=0.8)
            page.insert_text((x + 8, y + 14), str(val), fontname='china-s', fontsize=10)
    doc.save(path)
    print(f'已生成 PDF: {path.name}（前 {len(sub)} 行）')


def make_text_only_pdf(path: Path) -> None:
    """生成无表格的纯文字 PDF，用于验证网站的异常兜底提示。"""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname='china-s')
    page.insert_text((50, 60), '这是一份纯文字实验说明文档，不包含任何数据表格。', fontname='china-s', fontsize=12)
    doc.save(path)
    print(f'已生成异常测试 PDF: {path.name}')


def make_csv_variants(df: pd.DataFrame) -> None:
    """生成 UTF-16LE、Big5（繁体表头）与分号分隔 UTF-8 BOM 三种 CSV 样例，验证自动编码/分隔符识别。"""
    wm_str = df.astype(object)                              # 保持原始文本输出，避免浮点格式变化
    (OUT_DIR / '西瓜数据集4.0_UTF16.csv').write_bytes(wm_str.to_csv(index=False).encode('utf-16'))
    print('已生成 CSV: 西瓜数据集4.0_UTF16.csv')
    big5_df = wm_str.rename(columns={'编号': '編號'})        # 简体“编”在 Big5 中无对应码位，转为繁体
    (OUT_DIR / '西瓜数据集4.0_Big5.csv').write_bytes(big5_df.to_csv(index=False).encode('big5'))
    print('已生成 CSV: 西瓜数据集4.0_Big5.csv')
    (OUT_DIR / '西瓜数据集4.0_分号分隔.csv').write_bytes(wm_str.to_csv(index=False, sep=';').encode('utf-8-sig'))
    print('已生成 CSV: 西瓜数据集4.0_分号分隔.csv')


def main() -> None:
    """读取项目内置数据并生成全部演示文件。"""
    wm = pd.read_csv(ROOT / 'data' / 'watermelon_4.0.csv')
    iris = pd.read_csv(ROOT / 'data' / 'iris.csv', encoding='utf-8-sig')

    make_excel(wm, OUT_DIR / '西瓜数据集4.0.xlsx', '西瓜4.0')
    make_word(wm, OUT_DIR / '西瓜数据集4.0.docx', '西瓜数据集 4.0')
    make_pdf(wm, OUT_DIR / '西瓜数据集4.0.pdf', '西瓜数据集 4.0')

    make_excel(iris.drop(columns=['类别']), OUT_DIR / 'Iris_无标签.xlsx', 'Iris特征')
    make_word(iris, OUT_DIR / 'Iris_含类别.docx', 'Iris 鸢尾花数据集')
    make_pdf(iris, OUT_DIR / 'Iris_含类别.pdf', 'Iris 鸢尾花数据集')

    bad = wm.copy()
    bad['硬度等级'] = ['软', '中', '硬'] * (len(bad) // 3) + ['软'] * (len(bad) % 3)
    make_excel(bad, OUT_DIR / '异常_含非数值列.xlsx', '异常数据')
    make_text_only_pdf(OUT_DIR / '异常_纯文字.pdf')
    make_csv_variants(wm)


if __name__ == '__main__':
    main()
