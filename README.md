<h1 align="center">期货行情看板</h1>

<p align="center">看各品种日线涨跌、历史高低点和区间位置。</p>

<p align="center">
  <a href="https://nov12.github.io/qh/">
    <img src="docs/screenshots/open-dashboard.png" width="264" alt="打开在线行情看板">
  </a>
</p>

<p align="center">
  北京时间周一至周六 19:00 更新 ·
  <a href="https://github.com/nov12/summary-chinese-futures-market/tree/market-data"><strong>浏览日线归档</strong></a> ·
  <a href="https://raw.githubusercontent.com/nov12/summary-chinese-futures-market/market-data/daily.csv"><strong>查看 CSV 原文件</strong></a>
</p>

<p align="center">
  <a href="https://nov12.github.io/qh/">
    <img src="docs/screenshots/desktop.png" alt="在线期货行情看板的默认汇总视图，截图为示例数据">
  </a>
</p>

## 查行情

- **表格汇总** · 按涨跌排序，直接看品种接近或突破了多少天的高低点。
- **市场概览** · 看当日涨跌排行和各交易所覆盖的品种。
- **区间热力图** · 看各周期的收盘位置。0% 是区间最低，50% 在正中，100% 是区间最高。
- **价格走势** · 点击品种或热力图单元格，查看对应日线和开高低收。

手机上横向滑动表格时，品种列会固定在左侧。筛选后的结果可以导出为 CSV。

<p align="center">
  <img src="docs/screenshots/tablet.png" width="340" alt="平板上的区间热力图和收盘位置刻度">
  &ensp;
  <img src="docs/screenshots/mobile.png" width="218" alt="手机上的汇总表和顶部切换栏">
</p>

## 日线数据

本仓库的 `market-data` 分支保存两份文件。`daily.csv` 包含各品种的交易日和开高低收，`products.csv` 包含品种名称和回补记录。[查看归档分支](https://github.com/nov12/summary-chinese-futures-market/tree/market-data)

首次运行拉取历史数据。之后沿着每个品种已归档的最后一根日线补数据，正常交易日通常只请求最近三根。每次发布都用合并后的历史生成看板。

页面的「数据时间」来自最新一根日线的起始时间。新增和重新同步的记录也会在 CSV 的 `bar_time` 列保留这个时间。

## 本地试用

可以用示例数据离线打开看板，也可以自行部署、保存 HTML 或发送邮件。[运行与部署说明](docs/setup.md)
