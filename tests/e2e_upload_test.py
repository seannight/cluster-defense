# -*- coding: utf-8 -*-
"""Streamlit 聚类平台浏览器端到端（E2E）测试脚本。
覆盖：内置数据集回归、上传 Excel/Word/PDF/CSV 聚类与回放、单特征绘图、
多工作表切换、无表格 PDF 与非数值特征列的友好报错。
运行前提：先执行 streamlit run app/streamlit_app.py --server.port 8501 --server.headless true
运行方式：python tests/e2e_upload_test.py
"""
import sys                                                  # 系统退出码
from pathlib import Path                                    # 路径处理

from playwright.sync_api import sync_playwright, expect     # Playwright 同步浏览器接口与自动重试断言

ROOT = Path(__file__).resolve().parent.parent               # 项目根目录
SAMPLES = ROOT / 'sample_uploads'                           # 样例上传文件目录
FIGURES = ROOT / 'figures'                                  # 截图输出目录
BASE_URL = 'http://localhost:8501'                          # Streamlit 本地服务地址


def wait_idle(page) -> None:
    """等待 Streamlit 重绘结束（捕获 Stop 按钮出现并消失）。"""
    page.wait_for_timeout(150)
    stop_btn = page.get_by_role('button', name='Stop')
    try:
        stop_btn.wait_for(state='visible', timeout=1500)
        stop_btn.wait_for(state='hidden', timeout=15000)
    except Exception:
        page.wait_for_timeout(400)
    page.wait_for_timeout(150)


def click_radio(page, group_label: str, option_text: str) -> None:
    """点击指定单选组中的选项（点击外层 label 避免 Streamlit 隐藏 input 遮挡）。"""
    group = page.get_by_role('radiogroup', name=group_label)
    group.locator('label').filter(has_text=option_text).first.click()
    wait_idle(page)


def select_option(page, combobox_name: str, option_text: str) -> None:
    """在指定下拉框中选择选项并等待页面刷新完成。"""
    cb = page.get_by_role('combobox', name=combobox_name)
    cb.scroll_into_view_if_needed()
    open_btn = cb.locator('xpath=..').get_by_role('button', name='Open')
    if open_btn.count() > 0:                       # React Aria ComboBox 优先点右侧展开按钮
        open_btn.first.click()
    else:
        cb.click()
    page.get_by_role('option', name=option_text, exact=True).first.click()
    wait_idle(page)


def assert_no_crash(page, context: str) -> None:
    """断言页面没有出现 Streamlit 未捕获异常或错误提示。"""
    exc_count = page.locator('[data-testid="stException"]').count()
    err_count = page.locator('[data-testid="stAlert"][kind="error"]').count()
    assert exc_count == 0, f'{context}: 页面出现未捕获异常（stException）'
    assert err_count == 0, f'{context}: 页面出现错误提示（stAlert error）'


def metric_values(page) -> dict[str, str]:
    """读取当前页面所有 st.metric 指标卡的标签与数值。"""
    labels = page.locator('[data-testid="stMetricLabel"]').all_inner_texts()
    values = page.locator('[data-testid="stMetricValue"]').all_inner_texts()
    return {k: v for k, v in zip(labels, values)}


def upload_file(page, filename: str) -> None:
    """通过侧边栏文件上传控件上传指定样例文件并等待解析完成。"""
    page.locator('input[type="file"]').set_input_files(str(SAMPLES / filename))
    wait_idle(page)
    page.wait_for_timeout(800)


def clear_multiselect_and_pick(page, combobox_name: str, option_text: str) -> None:
    """点击多选框 Clear all 按钮清空全部已选项后，重新勾选一个选项。"""
    cb = page.get_by_role('combobox', name=combobox_name)
    group = cb.locator('xpath=ancestor::*[@role="group"][1]')
    group.get_by_role('button', name='Clear all').click()
    wait_idle(page)
    cb.scroll_into_view_if_needed()
    group.get_by_role('button', name='Open').first.click()
    page.get_by_role('option', name=option_text, exact=True).first.click()
    page.keyboard.press('Escape')
    wait_idle(page)


def main() -> None:
    """执行全部 E2E 测试场景并保存关键页面截图。"""
    FIGURES.mkdir(exist_ok=True)
    # 生成一个 4 行小 CSV 用于测试 K-means k 大于有效样本数时的友好提示
    tiny_csv = SAMPLES / '临时_小样本.csv'
    tiny_csv.write_text('编号,a,b\n1,0.1,0.2\n2,0.2,0.3\n3,0.3,0.4\n4,0.4,0.5\n', encoding='utf-8')

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 960})
        page.goto(BASE_URL, wait_until='networkidle')
        page.get_by_role('heading', name='聚类算法交互演示平台').wait_for(timeout=15000)

        # ---------- 场景 1：内置西瓜数据集 K-means 回归 ----------
        expect(page.locator('[data-testid="stMetric"]').filter(has_text='P（对齐）')).to_be_visible()
        assert_no_crash(page, '内置西瓜 K-means')
        m = metric_values(page)
        assert 'P（对齐）' in m, f'内置西瓜缺少指标卡: {m}'
        page.screenshot(path=str(FIGURES / 'shot_upload_00_builtin_kmeans.png'), full_page=True)
        print(f'[PASS] 场景1 内置西瓜 K-means: P={m.get("P（对齐）")}, F1={m.get("F1（对齐）")}')

        # ---------- 场景 2：内置 Iris + DBSCAN + 过程回放 ----------
        select_option(page, '选择数据集', 'Iris 鸢尾花')
        click_radio(page, '选择聚类算法', 'DBSCAN')
        page.locator('label').filter(has_text='启用逐步回放').first.click()
        page.wait_for_timeout(900)
        assert_no_crash(page, '内置 Iris DBSCAN 回放')
        assert page.locator('text=扩张步数').count() > 0, 'DBSCAN 回放步数滑块未出现'
        page.screenshot(path=str(FIGURES / 'shot_upload_01_builtin_iris_dbscan_replay.png'), full_page=True)
        print('[PASS] 场景2 内置 Iris DBSCAN 逐步回放正常')

        # 回到非回放模式并切到上传模式
        page.locator('label').filter(has_text='启用逐步回放').first.click()
        page.wait_for_timeout(600)
        click_radio(page, '数据来源', '上传文件')
        page.screenshot(path=str(FIGURES / 'shot_upload_02_upload_empty_guide.png'), full_page=True)

        # ---------- 场景 3：上传西瓜 Excel（K-means + DBSCAN + 回放） ----------
        upload_file(page, '西瓜数据集4.0.xlsx')
        click_radio(page, '选择聚类算法', 'K-means')
        assert_no_crash(page, '上传西瓜 Excel')
        assert '当前数据表共 30 行 × 3 列' in page.inner_text('main'), '西瓜 Excel 预览行列数不符'
        expect(page.locator('[data-testid="stMetric"]').filter(has_text='核心对象数')).to_have_count(0)
        m = metric_values(page)
        assert m.get('P（对齐）') == '1.000', f'西瓜 Excel K-means 指标异常: {m}'
        page.screenshot(path=str(FIGURES / 'shot_upload_03_watermelon_xlsx_kmeans.png'), full_page=True)
        print(f'[PASS] 场景3 上传西瓜 Excel K-means: {m}')

        click_radio(page, '选择聚类算法', 'DBSCAN')
        assert_no_crash(page, '上传西瓜 Excel DBSCAN 默认参数')
        print(f'[PASS] 场景3b 上传西瓜 Excel DBSCAN 标准化默认 eps=0.6: {metric_values(page)}')
        page.locator('label').filter(has_text='启用逐步回放').first.click()
        wait_idle(page)
        assert_no_crash(page, '上传西瓜 Excel DBSCAN 回放')
        page.screenshot(path=str(FIGURES / 'shot_upload_04_watermelon_xlsx_dbscan_replay.png'), full_page=True)
        print('[PASS] 场景4 上传西瓜 Excel DBSCAN 逐步回放正常')

        # ---------- 场景 5：上传西瓜 Word（K-means） ----------
        click_radio(page, '选择聚类算法', 'K-means')
        page.locator('label').filter(has_text='启用逐步回放').first.click()  # 关闭回放
        wait_idle(page)
        upload_file(page, '西瓜数据集4.0.docx')
        assert_no_crash(page, '上传西瓜 Word')
        assert '当前数据表共 30 行 × 3 列' in page.inner_text('main'), '西瓜 Word 预览行列数不符'
        print(f'[PASS] 场景5 上传西瓜 Word K-means: {metric_values(page)}')

        # ---------- 场景 6：上传西瓜 PDF（中文表头 + K-means） ----------
        upload_file(page, '西瓜数据集4.0.pdf')
        assert_no_crash(page, '上传西瓜 PDF')
        assert '当前数据表共 30 行 × 3 列' in page.inner_text('main'), '西瓜 PDF 预览行列数不符'
        page.screenshot(path=str(FIGURES / 'shot_upload_05_watermelon_pdf_kmeans.png'), full_page=True)
        print(f'[PASS] 场景6 上传西瓜 PDF K-means: {metric_values(page)}')

        # ---------- 场景 7：上传 Iris 含类别 PDF（真实标签 P/R/F1） ----------
        upload_file(page, 'Iris_含类别.pdf')
        assert_no_crash(page, '上传 Iris 含类别 PDF')
        m = metric_values(page)
        assert m.get('P（对齐）') not in (None, '—'), f'Iris PDF 有标签但未算出 P/R/F1: {m}'
        page.screenshot(path=str(FIGURES / 'shot_upload_06_iris_labeled_pdf_kmeans.png'), full_page=True)
        print(f'[PASS] 场景7 上传 Iris 含类别 PDF（前30行同类）: {m}')

        # ---------- 场景 8：上传 Iris 含类别 Word + 单特征绘图 ----------
        upload_file(page, 'Iris_含类别.docx')
        assert_no_crash(page, '上传 Iris Word')
        select_option(page, '真实类别列（可选）', '无')
        # 仅保留“花瓣长度”一个特征列，测试单特征纵轴展开逻辑
        clear_multiselect_and_pick(page, '特征列', '花瓣长度')
        assert_no_crash(page, '单特征 K-means')
        # 纵轴“样本序号”绘制在 matplotlib 图片中，这里校验侧边栏已进入单特征模式，截图中再核对纵轴文字
        assert '属性数 1' in page.locator('[data-testid="stSidebar"]').inner_text(), '单特征模式未生效'
        page.screenshot(path=str(FIGURES / 'shot_upload_07_single_feature_kmeans.png'), full_page=True)
        print(f'[PASS] 场景8 单特征 K-means 绘图与无标签参照: {metric_values(page)}')

        # 清空全部特征列，验证友好警告
        ms = page.get_by_role('combobox', name='特征列')
        ms.scroll_into_view_if_needed()
        ms.locator('xpath=ancestor::*[@role="group"][1]').get_by_role('button', name='Clear all').click()
        wait_idle(page)
        page.locator('text=请至少选择 1 个特征列').first.wait_for(timeout=8000)
        assert page.locator('[data-testid="stException"]').count() == 0, '清空特征列出现未捕获异常'
        print('[PASS] 场景8b 清空特征列触发中文警告，无 Traceback')

        # ---------- 场景 9：无标签 Iris Excel 恢复多特征 ----------
        upload_file(page, 'Iris_无标签.xlsx')
        select_option(page, '样本编号列（可选）', '无')
        assert_no_crash(page, '上传 Iris 无标签 Excel')
        print(f'[PASS] 场景9 上传 Iris 无标签 Excel: {metric_values(page)}')

        # ---------- 场景 10：异常文件——纯文字 PDF ----------
        upload_file(page, '异常_纯文字.pdf')
        page.locator('text=未能从 PDF 文件中提取到表格或规则分隔的文本数据').first.wait_for(timeout=8000)
        assert page.locator('[data-testid="stException"]').count() == 0, '纯文字 PDF 出现未捕获异常'
        page.screenshot(path=str(FIGURES / 'shot_upload_08_error_no_table_pdf.png'), full_page=True)
        print('[PASS] 场景10 纯文字 PDF 友好报错，无 Traceback')

        # ---------- 场景 11：异常数据——手动勾选非数值特征列 ----------
        upload_file(page, '异常_含非数值列.xlsx')
        assert_no_crash(page, '异常 Excel 默认数值列')
        select_option(page, '特征列', '硬度等级')
        page.keyboard.press('Escape')
        page.locator('text=包含非数值内容，无法参与聚类').first.wait_for(timeout=8000)
        assert page.locator('[data-testid="stException"]').count() == 0, '非数值列出现未捕获异常'
        page.screenshot(path=str(FIGURES / 'shot_upload_09_error_non_numeric_col.png'), full_page=True)
        print('[PASS] 场景11 手动勾选非数值列触发中文警告，无 Traceback')

        # ---------- 场景 12：多编码与分隔符 CSV（UTF-16LE / Big5 / 分号分隔） ----------
        for csv_name in ['西瓜数据集4.0_UTF16.csv', '西瓜数据集4.0_Big5.csv', '西瓜数据集4.0_分号分隔.csv']:
            upload_file(page, csv_name)
            assert_no_crash(page, f'上传 {csv_name}')
            assert '当前数据表共 30 行 × 3 列' in page.inner_text('main'), f'{csv_name} 预览行列数不符'
            m = metric_values(page)
            assert m.get('P（对齐）') == '1.000', f'{csv_name} K-means 指标异常: {m}'
            page.screenshot(path=str(FIGURES / f'shot_upload_csv_{csv_name}.png'), full_page=True)
            print(f'[PASS] 场景12 {csv_name} 自动识别编码与分隔符: P={m.get("P（对齐）")}')

        # ---------- 场景 13：小样本 CSV 的 k 上限自动收敛 ----------
        upload_file(page, '临时_小样本.csv')
        assert_no_crash(page, '4行 CSV 上传')
        assert '当前数据表共 4 行' in page.inner_text('main'), '小样本 CSV 预览行数不符'
        k_slider = page.get_by_role('slider', name='簇数 k')
        aria_max = k_slider.get_attribute('max')
        assert aria_max == '4', f'4 行样本时 k 上限应收敛为 4，实际为 {aria_max}'
        page.screenshot(path=str(FIGURES / 'shot_upload_10_small_csv_k_guard.png'), full_page=True)
        print('[PASS] 场景13 小样本 CSV k 上限自动收敛为样本数，无 Traceback')

        browser.close()
    print('\n全部 13 组浏览器端到端场景验证通过！截图已保存至 figures/shot_upload_*.png')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'[FAIL] E2E 测试失败: {exc}', file=sys.stderr)
        sys.exit(1)
