# -*- coding: utf-8 -*-
"""Streamlit Cloud 线上部署地址的浏览器端到端验证脚本。
运行方式：python tests/e2e_live_test.py
"""
import sys                                                  # 系统退出码
from pathlib import Path                                    # 路径处理

from playwright.sync_api import sync_playwright, expect     # Playwright 浏览器接口

ROOT = Path(__file__).resolve().parent.parent               # 项目根目录
SAMPLES = ROOT / 'sample_uploads'                           # 样例上传文件目录
FIGURES = ROOT / 'figures'                                  # 截图输出目录
LIVE_URL = 'https://cluster-defense-demo.streamlit.app/'    # 线上部署地址


def wait_idle(page, app) -> None:
    """等待 iframe 内的 Streamlit 重绘结束。"""
    page.wait_for_timeout(400)
    stop_btn = app.get_by_role('button', name='Stop')
    try:
        stop_btn.wait_for(state='visible', timeout=1500)
        stop_btn.wait_for(state='hidden', timeout=20000)
    except Exception:
        page.wait_for_timeout(500)
    page.wait_for_timeout(200)


def click_radio(page, app, group_label: str, option_text: str) -> None:
    """点击指定单选组中的选项。"""
    app.get_by_role('radiogroup', name=group_label).locator('label').filter(has_text=option_text).first.click()
    wait_idle(page, app)


def upload_file(page, app, filename: str) -> None:
    """上传样例文件并等待解析完成。"""
    app.locator('input[type="file"]').set_input_files(str(SAMPLES / filename))
    wait_idle(page, app)
    page.wait_for_timeout(1000)


def assert_no_crash(app, context: str) -> None:
    """断言页面无未捕获异常或错误提示。"""
    assert app.locator('[data-testid="stException"]').count() == 0, f'{context}: 出现未捕获异常'
    assert app.locator('[data-testid="stAlert"][kind="error"]').count() == 0, f'{context}: 出现错误提示'


def metric_values(app) -> dict[str, str]:
    """读取当前页面所有指标卡的标签与数值。"""
    labels = app.locator('[data-testid="stMetricLabel"]').all_inner_texts()
    values = app.locator('[data-testid="stMetricValue"]').all_inner_texts()
    return {k: v for k, v in zip(labels, values)}


def main() -> None:
    """对线上地址依次验证内置数据与 Excel / Word / PDF 上传分析。"""
    FIGURES.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 960})
        page.goto(LIVE_URL, wait_until='domcontentloaded')
        app = page.frame_locator('iframe[title="streamlitApp"]')
        expect(app.get_by_role('heading', name='聚类算法交互演示平台')).to_be_visible(timeout=30000)
        expect(app.locator('[data-testid="stMetric"]').filter(has_text='P（对齐）')).to_be_visible(timeout=30000)
        assert_no_crash(app, '线上内置西瓜')
        print(f'[PASS] 线上内置西瓜 K-means: {metric_values(app)}')

        click_radio(page, app, '数据来源', '上传文件')
        page.screenshot(path=str(FIGURES / 'live_00_upload_guide.png'), full_page=True)

        upload_file(page, app, '西瓜数据集4.0.xlsx')
        click_radio(page, app, '选择聚类算法', 'K-means')
        assert_no_crash(app, '线上上传西瓜 Excel')
        assert '当前数据表共 30 行 × 3 列' in app.locator('main').inner_text(), 'Excel 行列数不符'
        m = metric_values(app)
        assert m.get('P（对齐）') == '1.000', f'线上 Excel K-means 指标异常: {m}'
        page.screenshot(path=str(FIGURES / 'live_01_watermelon_xlsx.png'), full_page=True)
        print(f'[PASS] 线上上传西瓜 Excel K-means: {m}')

        click_radio(page, app, '选择聚类算法', 'DBSCAN')
        assert_no_crash(app, '线上上传西瓜 Excel DBSCAN')
        print(f'[PASS] 线上上传西瓜 Excel DBSCAN: {metric_values(app)}')
        app.locator('label').filter(has_text='启用逐步回放').first.click()
        wait_idle(page, app)
        assert_no_crash(app, '线上上传西瓜 DBSCAN 回放')
        assert app.get_by_text('扩张步数').count() > 0, 'DBSCAN 回放步数未出现'
        print('[PASS] 线上上传西瓜 Excel DBSCAN 逐步回放正常')

        click_radio(page, app, '选择聚类算法', 'K-means')
        app.locator('label').filter(has_text='启用逐步回放').first.click()
        wait_idle(page, app)
        upload_file(page, app, '西瓜数据集4.0.docx')
        assert_no_crash(app, '线上上传西瓜 Word')
        assert '当前数据表共 30 行 × 3 列' in app.locator('main').inner_text(), 'Word 行列数不符'
        assert metric_values(app).get('P（对齐）') == '1.000', '线上 Word K-means 指标异常'
        print(f'[PASS] 线上上传西瓜 Word K-means: {metric_values(app)}')

        upload_file(page, app, '西瓜数据集4.0.pdf')
        assert_no_crash(app, '线上上传西瓜 PDF')
        assert '当前数据表共 30 行 × 3 列' in app.locator('main').inner_text(), 'PDF 行列数不符'
        assert metric_values(app).get('P（对齐）') == '1.000', '线上 PDF K-means 指标异常'
        page.screenshot(path=str(FIGURES / 'live_02_watermelon_pdf.png'), full_page=True)
        print(f'[PASS] 线上上传西瓜 PDF K-means: {metric_values(app)}')

        upload_file(page, app, 'Iris_含类别.pdf')
        assert_no_crash(app, '线上上传 Iris 含类别 PDF')
        m = metric_values(app)
        assert m.get('P（对齐）') not in (None, '—'), f'线上 Iris PDF 标签指标异常: {m}'
        print(f'[PASS] 线上上传 Iris 含类别 PDF: {m}')

        for csv_name in ['西瓜数据集4.0_UTF16.csv', '西瓜数据集4.0_Big5.csv', '西瓜数据集4.0_分号分隔.csv']:
            upload_file(page, app, csv_name)
            assert_no_crash(app, f'线上上传 {csv_name}')
            assert '当前数据表共 30 行 × 3 列' in app.locator('main').inner_text(), f'{csv_name} 行列数不符'
            m = metric_values(app)
            assert m.get('P（对齐）') == '1.000', f'线上 {csv_name} K-means 指标异常: {m}'
            page.screenshot(path=str(FIGURES / f'live_csv_{csv_name}.png'), full_page=True)
            print(f'[PASS] 线上上传 {csv_name}: {m}')

        upload_file(page, app, '异常_纯文字.pdf')
        app.get_by_text('未能从 PDF 文件中提取到表格或规则分隔的文本数据').first.wait_for(timeout=10000)
        assert_no_crash(app, '线上纯文字 PDF 异常提示')
        page.screenshot(path=str(FIGURES / 'live_03_error_no_table_pdf.png'), full_page=True)
        print('[PASS] 线上纯文字 PDF 友好报错，无 Traceback')

        browser.close()
    print('\n线上部署地址全部 7 组浏览器端到端验证通过！截图见 figures/live_*.png')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'[FAIL] 线上 E2E 验证失败: {exc}', file=sys.stderr)
        sys.exit(1)
