# -*- coding: utf-8 -*-
"""多格式表格解析模块（src/file_parser.py）单元测试。
所有测试文件均通过 pytest 的 tmp_path fixture 在临时目录中动态生成，不污染项目目录。
"""
import sys
from pathlib import Path

import docx
import fitz                                        # PyMuPDF：绘制带边框的 PDF 表格
import numpy as np
import openpyxl                                    # 校验 .xlsm 工作簿
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent       # 项目根目录
sys.path.insert(0, str(ROOT / 'src'))               # 让测试可以直接 import src 下的模块

from file_parser import (                           # noqa: E402
    MAX_ROWS,
    SUPPORTED_EXTS,
    build_dataset,
    extract_tables,
)


def _make_xlsx_bytes(tmp_path: Path) -> bytes:
    """生成包含多工作表、中文表头、缺失值、空行空列和类别列的 Excel 文件。"""
    df1 = pd.DataFrame({
        ' 编号 ': ['S1', 'S2', 'S3', 'S4', 'S5'],
        '特征A': ['10', '20', '30', '40', '异常值'],   # 4/5 = 80% 可转数值，应整列转 float
        '特征B': [0.5, np.nan, 1.5, 2.5, 3.5],          # 含原始缺失值
        '类别': [' 甲 ', '乙', '甲', '丙', '乙'],       # 纯文本类别列，保留字符串
        '': [None, None, None, None, None],             # 全空列：应被删除
        '全空行测试': [1, 2, 3, 4, 5],
    })
    df1.loc[len(df1)] = [None, None, None, None, None, None]  # 追加全空行
    df2 = pd.DataFrame({'特征X': [1.0, 2.0, 3.0], '特征Y': [4.0, 5.0, 6.0]})
    path = tmp_path / '样本.xlsx'
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        df1.to_excel(writer, sheet_name='样本数据', index=False)
        df2.to_excel(writer, sheet_name='第二张表', index=False)
        pd.DataFrame().to_excel(writer, sheet_name='空表', index=False)  # 完全空表：应跳过
    return path.read_bytes()


def test_extract_excel_multi_sheet_and_cleaning(tmp_path):
    """Excel 多工作表解析：跳过空表、清理列名、删除全空行列、按 80% 阈值转数值。"""
    tables = extract_tables(_make_xlsx_bytes(tmp_path), '样本.xlsx')
    assert len(tables) == 2                           # 空表被跳过，仅保留 2 张有效表
    df = tables[0]
    assert df.shape == (5, 5)                         # 5 个有效样本，删除 1 个全空行与 1 个全空列
    assert list(df.columns) == ['编号', '特征A', '特征B', '类别', '全空行测试']  # 表头去空格
    assert df['编号'].tolist() == ['S1', 'S2', 'S3', 'S4', 'S5']
    assert df['类别'].tolist() == ['甲', '乙', '甲', '丙', '乙']  # 字符串去首尾空白
    assert pd.api.types.is_float_dtype(df['特征A'])   # 80% 可转数值 -> 整列转 float
    assert df['特征A'].iloc[:4].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert np.isnan(df['特征A'].iloc[4])              # 无法转换的个别值置为 NaN
    assert np.isnan(df['特征B'].iloc[1])              # 原始缺失值保留为 NaN
    assert tables[1].shape == (3, 2)


def test_extract_xlsm_and_duplicate_columns(tmp_path):
    """支持 .xlsm 后缀；对未自动去重的字面重复列名（如 Word 表头）追加 _2 后缀。"""
    path = tmp_path / '宏表.xlsm'
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(['数值', '标签'])
    ws.append([1, 'A'])
    ws.append([3, 'B'])
    wb.save(path)
    tables = extract_tables(path.read_bytes(), '宏表.xlsm')
    assert len(tables) == 1
    assert list(tables[0].columns) == ['数值', '标签']

    doc = docx.Document()
    table = doc.add_table(rows=3, cols=3)
    for r, row in enumerate([['数值', '数值', '标签'], ['1', '2', 'A'], ['3', '4', 'B']]):
        for c, val in enumerate(row):
            table.cell(r, c).text = val
    doc.save(tmp_path / 'dup.docx')
    dup_tables = extract_tables((tmp_path / 'dup.docx').read_bytes(), 'dup.docx')
    assert list(dup_tables[0].columns) == ['数值', '数值_2', '标签']


def test_extract_csv_utf8_bom_and_gbk(tmp_path):
    """CSV 依次尝试 utf-8-sig 与 gbk 解码，并清除表头 BOM 与空白。"""
    text = '﻿ 编号 , 密度 , 含糖率 , 类别 \n1,0.12,0.23,好瓜\n2,0.45,0.31,坏瓜\n'
    utf8_path = tmp_path / 'bom.csv'
    utf8_path.write_bytes(text.encode('utf-8'))
    tables = extract_tables(utf8_path.read_bytes(), 'bom.csv')
    assert len(tables) == 1
    assert list(tables[0].columns) == ['编号', '密度', '含糖率', '类别']
    assert tables[0]['密度'].tolist() == [0.12, 0.45]

    gbk_path = tmp_path / 'gbk.csv'
    gbk_path.write_bytes('编号,特征,类别\n1,3.5,甲\n2,4.5,乙\n'.encode('gbk'))
    tables_gbk = extract_tables(gbk_path.read_bytes(), 'gbk.csv')
    assert tables_gbk[0]['类别'].tolist() == ['甲', '乙']


def test_extract_csv_utf16_and_bomless_utf16(tmp_path):
    """兼容 Excel / PowerShell 导出的 UTF-16LE/BE（带 BOM）以及无 BOM 的 UTF-16LE。"""
    text = '编号,密度,类别\n1,0.12,好瓜\n2,0.45,坏瓜\n'
    for name, raw in [
        ('utf16le.csv', text.encode('utf-16')),                  # 带 FF FE BOM
        ('utf16be.csv', text.encode('utf-16-be')),               # 无 BOM 大端
        ('utf16_nobom.csv', text.encode('utf-16-le')),           # 无 BOM 小端
    ]:
        tables = extract_tables(raw, name)
        assert len(tables) == 1
        assert list(tables[0].columns) == ['编号', '密度', '类别']
        assert tables[0]['类别'].tolist() == ['好瓜', '坏瓜']


def test_extract_csv_big5_gb18030_and_cp1252(tmp_path):
    """兼容繁体 Big5、含生僻四字节字的 GB18030、西欧 Windows-1252 编码。"""
    big5 = extract_tables('編號,密度,類別\n1,0.12,好瓜\n2,0.45,壞瓜\n'.encode('big5'), 'big5.csv')[0]
    assert list(big5.columns) == ['編號', '密度', '類別']
    assert big5['類別'].tolist() == ['好瓜', '壞瓜']

    gb4 = extract_tables('编号,密度,类别\n1,0.12,𠮷好瓜\n2,0.45,坏瓜\n'.encode('gb18030'), 'gb4.csv')[0]
    assert gb4['类别'].tolist() == ['𠮷好瓜', '坏瓜']

    western = extract_tables('id,score,label\n1,0.12,café\n2,0.45,naïve\n'.encode('cp1252'), 'western.csv')[0]
    assert western['label'].tolist() == ['café', 'naïve']


def test_extract_csv_custom_delimiters_and_bad_byte_fallback(tmp_path):
    """自动识别分号、Tab、竖线分隔符；UTF-8 末尾截断个别坏字节时容错替换而不是乱码或报错。"""
    text = '编号,密度,类别\n1,0.12,好瓜\n2,0.45,坏瓜\n'
    for sep in (';', '\t', '|'):
        tables = extract_tables(text.replace(',', sep).encode('utf-8'), f'sep_{ord(sep)}.csv')
        assert tables[0].shape == (2, 3)
        assert tables[0]['类别'].tolist() == ['好瓜', '坏瓜']

    truncated = text.encode('utf-8')[:-2] + b'\xe5\xa5'           # 末尾截断的 UTF-8 三字节序列
    tables = extract_tables(truncated, 'truncated.csv')
    assert tables[0].shape[0] >= 1
    assert '好瓜' in tables[0].to_string()


def test_extract_mislabeled_xlsx_and_html_csv(tmp_path):
    """改名为 .csv 的 Excel 文件与网页导出的 HTML 表格 CSV 均能正确识别。"""
    xlsx_bytes = _make_xlsx_bytes(tmp_path)
    tables = extract_tables(xlsx_bytes, 'renamed.csv')
    assert len(tables) == 2

    html = ('<html><body><table><tr><th>编号</th><th>密度</th></tr>'
            '<tr><td>1</td><td>0.12</td></tr><tr><td>2</td><td>0.45</td></tr></table></body></html>')
    html_tables = extract_tables(html.encode('utf-8'), 'export.csv')
    assert len(html_tables) == 1
    assert html_tables[0]['密度'].tolist() == [0.12, 0.45]


def test_parse_csv_and_excel_row_cap(tmp_path):
    """解析阶段即限制最大读取行数（MAX_ROWS + 1），避免超大文件撑爆内存。"""
    big_csv = ('a,b\n' + ''.join(f'{i},{i + 1}\n' for i in range(MAX_ROWS + 500))).encode('utf-8')
    tables = extract_tables(big_csv, 'big.csv')
    assert len(tables[0]) == MAX_ROWS + 1


def test_extract_docx_table(tmp_path):
    """Word 表格解析：首行作表头，清除单元格内部换行与首尾空白，跳过无表格段落。"""
    doc = docx.Document()
    doc.add_paragraph('这是正文段落，不应被当作表格。')
    table = doc.add_table(rows=4, cols=3)
    table.style = 'Table Grid'
    data = [
        [' 样本编号 ', '长度', '类别'],
        [' A01 ', ' 1.5\n', ' 甲 '],
        ['A02', '2.5', '乙'],
        ['A03', '3.5', '甲'],
    ]
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            table.cell(r, c).text = val
    path = tmp_path / '表格.docx'
    doc.save(path)
    tables = extract_tables(path.read_bytes(), '表格.docx')
    assert len(tables) == 1
    df = tables[0]
    assert list(df.columns) == ['样本编号', '长度', '类别']
    assert df['样本编号'].tolist() == ['A01', 'A02', 'A03']
    assert df['长度'].tolist() == [1.5, 2.5, 3.5]
    assert df['类别'].tolist() == ['甲', '乙', '甲']


def test_extract_docx_ragged_rows(tmp_path):
    """Word 表格数据行长度不足表头列数时补 None，超出时截断。"""
    doc = docx.Document()
    table = doc.add_table(rows=3, cols=3)
    for c, h in enumerate(['编号', '特征1', '特征2']):
        table.cell(0, c).text = h
    # 将第二行前两列横向合并：row.cells 会重复合并单元格文本（等效多出一格），这里用底层 XML 构造缺格行
    from docx.oxml import OxmlElement
    tr = table.rows[1]._tr
    tr.remove(table.rows[1].cells[2]._tc)           # 删除末尾单元格，制造不足 3 列的行
    table.rows[2].cells[0].text = 'B01'
    table.rows[2].cells[1].text = '5'
    table.rows[2].cells[2].text = '6'
    table.rows[1].cells[0].text = 'A01'
    table.rows[1].cells[1].text = '4'
    path = tmp_path / 'ragged.docx'
    doc.save(path)
    tables = extract_tables(path.read_bytes(), 'ragged.docx')
    assert tables[0].shape[1] == 3
    assert pd.isna(tables[0].iloc[0, 2])              # 缺格补 None（清洗后为 NaN）
    assert tables[0].iloc[1].tolist() == ['B01', 5.0, 6.0]


def _draw_pdf_table(path: Path, with_borders: bool = True):
    """用 PyMuPDF 绘制 PDF 表格；with_borders=True 时画出完整横竖边框线。"""
    font_path = Path('C:/Windows/Fonts/simhei.ttf')
    use_cn = font_path.exists()
    headers = ['编号', '特征A', '特征B'] if use_cn else ['ID', 'FeatA', 'FeatB']
    rows = [['A1', '10.5', '20.5'], ['A2', '30.5', '40.5'], ['A3', '50.5', '60.5']]
    all_rows = [headers] + rows
    doc = fitz.open()
    page = doc.new_page(width=420, height=260)
    xs = [50, 160, 270, 380]
    ys = [50, 85, 120, 155, 190]
    if with_borders:
        for x in xs:                                  # 竖线
            page.draw_line((x, ys[0]), (x, ys[-1]), width=1)
        for y in ys:                                  # 横线
            page.draw_line((xs[0], y), (xs[-1], y), width=1)
    for r, row in enumerate(all_rows):
        for c, val in enumerate(row):
            if val.isascii():
                page.insert_text((xs[c] + 12, ys[r] + 24), val, fontname='helv', fontsize=11)
            else:
                page.insert_text((xs[c] + 12, ys[r] + 24), val,
                                 fontname='simhei', fontfile=str(font_path), fontsize=11)
    doc.save(path)


def test_extract_pdf_ruled_table(tmp_path):
    """带边框线的 PDF 表格可被 pdfplumber 直接识别。"""
    path = tmp_path / 'ruled.pdf'
    _draw_pdf_table(path, with_borders=True)
    tables = extract_tables(path.read_bytes(), 'ruled.pdf')
    assert len(tables) == 1
    df = tables[0]
    assert df.shape == (3, 3)
    assert df.iloc[:, 0].tolist() == ['A1', 'A2', 'A3']
    assert df.iloc[:, 1].tolist() == [10.5, 30.5, 50.5]
    assert df.iloc[:, 2].tolist() == [20.5, 40.5, 60.5]


def test_extract_pdf_text_fallback(tmp_path):
    """无表格线 PDF 走文本兜底：按连续空白/逗号切分，首行含非数字文本即识别为表格。"""
    path = tmp_path / 'aligned.pdf'
    _draw_pdf_table(path, with_borders=False)
    tables = extract_tables(path.read_bytes(), 'aligned.pdf')
    assert len(tables) == 1
    assert tables[0].shape == (3, 3)
    assert tables[0].iloc[:, 1].tolist() == [10.5, 30.5, 50.5]


def test_extract_pdf_comma_fallback(tmp_path):
    """无表格线 PDF 逗号分隔文本兜底解析。"""
    path = tmp_path / 'comma.pdf'
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), 'ID,Score,Label', fontname='helv', fontsize=11)
    page.insert_text((50, 70), '1,88.5,A', fontname='helv', fontsize=11)
    page.insert_text((50, 90), '2,92.0,B', fontname='helv', fontsize=11)
    doc.save(path)
    tables = extract_tables(path.read_bytes(), 'comma.pdf')
    assert len(tables) == 1
    assert list(tables[0].columns) == ['ID', 'Score', 'Label']
    assert tables[0]['Score'].tolist() == [88.5, 92.0]


def test_extract_errors(tmp_path):
    """不支持的格式、空文件、空白 PDF 与无法识别的 CSV 均抛出中文 ValueError。"""
    assert SUPPORTED_EXTS == {'.xlsx', '.xlsm', '.csv', '.docx', '.pdf'}
    assert MAX_ROWS == 1000

    with pytest.raises(ValueError, match='不支持的文件格式'):
        extract_tables(b'hello', 'notes.txt')
    with pytest.raises(ValueError, match='空'):
        extract_tables(b'', 'empty.csv')

    blank_pdf = tmp_path / 'blank.pdf'
    doc = fitz.open()
    doc.new_page()
    doc.save(blank_pdf)
    with pytest.raises(ValueError, match='PDF'):
        extract_tables(blank_pdf.read_bytes(), 'blank.pdf')

    bad_csv = tmp_path / 'bad.csv'
    bad_csv.write_bytes(b'\xff\xfe\x00\x81\x81')     # 既非合法 UTF-8 也非合法 GBK
    with pytest.raises(ValueError, match='CSV'):
        extract_tables(bad_csv.read_bytes(), 'bad.csv')


def test_build_dataset_full_pipeline(tmp_path):
    """build_dataset：剔除含缺失/inf 的行、按出现顺序编码标签、提取编号并标准化。"""
    df = pd.DataFrame({
        'id': ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'],
        'f1': [10.0, 20.0, np.inf, 40.0, 50.0, 60.0],
        'f2': ['1.0', '2.0', '3.0', '4.0', '5.0', '6.0'],
        'label': ['乙', '甲', '乙', '甲', '乙', None],   # S3 特征 inf、S6 标签缺失 -> 剔除 2 行
        'unused': ['x', 'y', 'z', 'w', 'v', 'u'],        # 未选列的缺失不应触发剔除
    })
    df.loc[3, 'unused'] = np.nan
    X, y, feat_names, ids, dropped = build_dataset(
        df, feature_cols=['f1', 'f2'], label_col='label', id_col='id', standardize_flag=True
    )
    assert X.shape == (4, 2)
    assert X.dtype == float
    assert feat_names == ['f1', 'f2']
    assert y.tolist() == [0, 1, 1, 0]                 # '乙' 先出现编码为 0，'甲' 编码为 1
    assert np.issubdtype(y.dtype, np.integer)
    assert ids.tolist() == ['S1', 'S2', 'S4', 'S5']
    assert dropped == 2
    np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-12)  # 标准化后均值为 0
    np.testing.assert_allclose(X.std(axis=0), 1.0, atol=1e-12)   # 标准化后标准差为 1


def test_build_dataset_numeric_id_with_missing():
    """回归测试：数值型编号列含缺失值时，掩码需可写，不能报 output array is read-only。"""
    df = pd.DataFrame({
        '编号': [1.0, 2.0, np.nan, 4.0],
        '密度': [0.7, 0.6, 0.5, 0.8],
        '含糖率': [0.2, 0.1, 0.3, 0.4],
    })
    X, y, names, ids, dropped = build_dataset(df, ['密度', '含糖率'], id_col='编号')
    assert X.shape == (3, 2)
    assert y is None
    assert dropped == 1
    assert ids.tolist() == [1.0, 2.0, 4.0]


def test_build_dataset_defaults_and_limits():
    """默认编号 1..n、无标签时 y=None、关闭标准化保留原值，以及各类参数校验。"""
    df = pd.DataFrame({'a': [3.0, 1.0, 2.0, 4.0], 'b': [10, 20, 30, 40]})
    X, y, names, ids, dropped = build_dataset(df, ['a', 'b'], standardize_flag=False)
    np.testing.assert_array_equal(X, df.to_numpy(dtype=float))
    assert y is None
    assert names == ['a', 'b']
    assert ids.tolist() == [1, 2, 3, 4]
    assert dropped == 0

    with pytest.raises(ValueError, match='样本数 1001 超过上限 1000 行'):
        build_dataset(pd.DataFrame({'a': range(1001)}), ['a'])

    with pytest.raises(ValueError, match='请至少选择 1 个特征列'):
        build_dataset(df, [])

    bad_df = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': ['高', '2.0', '3.0']})
    with pytest.raises(ValueError, match='特征列 "b" 包含非数值内容'):
        build_dataset(bad_df, ['b'])

    short_df = pd.DataFrame({'a': [1.0, np.nan, np.inf, 4.0]})
    with pytest.raises(ValueError, match='有效数值样本不足 3 行'):
        build_dataset(short_df, ['a'])

    with pytest.raises(ValueError, match='不存在'):
        build_dataset(df, ['missing_col'])
