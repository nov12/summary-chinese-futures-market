# 中国期货行情看板

> **[打开在线行情看板 ↗](https://nov12.github.io/qh/)**

用天勤量化的期货品种指数日线（`KQ.i@`）查看中国期货市场的涨跌与近期高低点。报表是一个独立的 HTML 文件，可以直接打开，也可以发布到 GitHub Pages。

打开页面即可查看表格汇总。顶部导航可切换视图，切换时保留搜索和筛选条件。

| 视图 | 用法 |
| --- | --- |
| 表格汇总 | 按涨跌、价格、区间位置或极值距离排序。可选择一个周期，也可同时查看全部周期的高低点。点击品种查看走势。 |
| 市场概览 | 看全市场上涨、下跌和接近极值的品种数量，查看当日涨跌排行和交易所分布。 |
| 区间热力图 | 对比收盘价在多个历史高低区间中的位置，点击单元格跳到对应周期的走势。 |
| 价格走势 | 切换品种和周期，使用鼠标、触屏或方向键查阅各日开、高、低、收。 |

可以按品种名称或代码搜索，按交易所和极值状态筛选。小屏上横向滚动表格时，品种列固定在左侧。CSV 导出包含当前筛选范围内的品种和所有统计周期。

## 页面截图

以下截图使用示例行情。电脑端打开时默认显示表格汇总。

![电脑端的默认表格汇总](docs/screenshots/desktop.png)

| 平板端的市场概览 | 手机端的表格汇总 |
| --- | --- |
| <img src="docs/screenshots/tablet.png" width="410" alt="平板端的市场概览和涨跌排行"> | <img src="docs/screenshots/mobile.png" width="260" alt="手机端顶部导航和可横向滚动的表格汇总"> |

## GitHub Pages 每日更新

工作流在北京时间（UTC+8）**周一至周六 19:00** 排队执行，也支持手动运行。周六和节假日展示最近可用交易日的行情。生成成功后部署看板，抓取或构建失败时保留上一次成功发布的页面。[发布工作流](.github/workflows/daily-pages.yml)

1. 在仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
2. 在 **Settings → Secrets and variables → Actions** 新建仓库 Secrets `TQ_USERNAME` 和 `TQ_PASSWORD`，填入可读取期货指数日线的天勤账号。
3. 工作流合入默认分支后，在 **Actions → 更新期货行情并发布 Pages → Run workflow** 手动运行一次。首次部署后的入口是 [个人站点的 /qh/](https://nov12.github.io/qh/)，它会跳转到 [期货项目看板](https://nov12.github.io/summary-chinese-futures-market/)。

个人站点的 `qh/index.html` 只存放跳转入口。每天的看板发布和 CSV 归档由期货项目仓库独立完成。

## 日线归档

首次运行读取所需的历史行情，并在本仓库创建 `market-data` 分支。`daily.csv` 保存交易所、品种代码、交易日和开高低收，`products.csv` 记录品种名称和回补深度。CSV 只在内容变化时提交。

后续按品种从归档最后一个交易日补数据，常规更新通常只请求最近三根日线。重叠日期以新数据覆盖，已有历史继续保留。新增品种、较长的中断或更长统计周期会触发相应范围的回补。生成页面时使用合并后的历史。

公开仓库的 CSV 和 Pages 页面都可被公开访问。启用归档前，请确认数据源许可覆盖公开发布。

## 本地运行

推荐 Python 3.12。先安装依赖：

```bash
python -m pip install -r requirements.txt
```

生成标注为「示例数据」的离线报表，无需账号：

```bash
python main.py --demo
```

打开 `site/index.html`。要生成正式数据，可先设置环境变量 `TQ_USERNAME` 和 `TQ_PASSWORD`，再执行：

```bash
python main.py --output site/index.html
```

本地也可用 `--archive 数据目录` 跨次运行复用日线 CSV。

原有 YAML 配置仍可用于定制周期、HTML 保存路径和邮件。复制 [config.sample.yaml](config.sample.yaml) 为 `config.yaml`，填写配置后运行 `python main.py`。程序优先读取 `/etc/scfm_config.yaml`，也可用 `--config 路径` 指定文件。命令带 `--output` 或 `--demo` 时只生成 HTML。

Docker 镜像使用当前检出的项目构建：

```bash
docker build -t chinese-futures .
docker run --rm -v "$PWD:/workdir" chinese-futures python /app/main.py --demo
```

## 统计口径

- 默认周期为 91、182、365 和 547 个自然日。窗口截至该品种最新可用日线，历史不足时使用已有记录。
- 日涨跌按相邻日线收盘价计算。收盘价区间位置用 0% 表示周期最低，100% 表示周期最高。区间没有波动时显示「—」。
- 极值距离以当日高点或低点各自为基准。距离不超过 5% 时显示最接近的极值。距离相同取更长周期，高低点再并列时取高点。
- 总览的涨跌排行只统计页面所列最新交易日。较早的日线和覆盖缺口在页面上单独标示。
