# 运行与部署

## 本地预览

使用 Python 3.12。在项目目录中安装依赖并生成示例页面，双击打开 `site/index.html` 即可查看。

```bash
python -m pip install -r requirements.txt
python main.py --demo
```

要生成行情报表，设置 `TQ_USERNAME` 和 `TQ_PASSWORD` 后运行：

```bash
python main.py --archive ./market-archive --output site/index.html
```

`--archive` 在这个目录里保存日线 CSV，下次只补需要的数据。复制 [config.sample.yaml](../config.sample.yaml) 为 `config.yaml` 后，`python main.py` 也可以按配置保存 HTML 和发送邮件。程序优先读取 `/etc/scfm_config.yaml`，用 `--config` 可以指定其他路径。带 `--output` 或 `--demo` 时只生成页面。

也可以用 Docker 生成示例：

```bash
docker build -t chinese-futures .
docker run --rm -v "$PWD:/workdir" chinese-futures python /app/main.py --demo
```

## 发布到 GitHub Pages

1. 在仓库 **Settings → Pages** 中选择 **GitHub Actions** 作为发布来源。
2. 在 **Settings → Secrets and variables → Actions** 中添加 `TQ_USERNAME` 和 `TQ_PASSWORD`。公开仓库的行情归档和网页都可被读取，请使用许可覆盖公开发布的行情来源。
3. 在默认分支的 **Actions → 更新期货行情并发布 Pages → Run workflow** 手动运行一次。之后由工作流定时更新，构建失败时保留上一次成功发布的页面。[发布工作流](../.github/workflows/daily-pages.yml)

这个项目的 `/qh/` 入口在个人站点上做静态跳转。日报和 CSV 更新都在期货项目仓库完成。[线上看板](https://nov12.github.io/qh/)

## 数据口径

- 日线来自天勤的期货品种指数（`KQ.i@`）。先取国债期货和黄金指数最近两根分钟线。最近两根属于下一交易日时，向前补查分钟线。取两者在看板交易日内最后一根已结束分钟线的起点加一分钟，显示较晚的北京时间。日线起点保存在归档的 `bar_time` 列。
- 只取已收盘的交易日。北京时间 15:30 之前，当天交易日（包括前一晚开始的夜盘）的日线仍在形成，不进入页面和归档，并清除归档中同一天的未完成记录；15:30 之后才纳入当天日线。手动运行也遵循这个规则。
- 默认区间为 91、182、365 和 547 个自然日，截止到各品种最新可用日线。历史不足时使用已有记录。
- 日涨跌比较相邻日线的收盘价。区间位置用 0% 表示周期最低、100% 表示周期最高。区间没有波动时显示「—」。
- 高低点状态以区间内较早的日线为参考。突破或跌破时显示最长的周期，同周期内取偏离幅度较大的一侧。距参考高低点不超过 5% 时显示最接近的一项，距离相同取更长周期。旁边的百分比按参考价计算。
- 总览统计最新交易日的涨跌。周六和节假日展示最近可用交易日，页面也会标示较早的日线和覆盖缺口。
