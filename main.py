"""Build a standalone market dashboard or run the configured local reports."""

import argparse
import logging
import os
from pathlib import Path

import yaml

from archive import read_archive, write_archive
from dashboard import write_dashboard
from market import DEFAULT_INTERVALS, normalize_intervals, summary_dataframe


logger = logging.getLogger(__name__)
TITLE = "期货市场近期高低点汇总表"


def load_config(path, required):
    if path is None:
        path = Path("/etc/scfm_config.yaml")
        if not path.exists():
            path = Path("config.yaml")
    if not required and not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def collect_snapshot(config, intervals, archive_dir=None):
    from tqdata import TqdataClient

    username = os.getenv("TQ_USERNAME") or config.get("username")
    password = os.getenv("TQ_PASSWORD") or config.get("password")
    if not username or not password:
        raise ValueError("请配置 TQ_USERNAME 和 TQ_PASSWORD，或填写 config.yaml 的 tqsdk 账号。")
    previous = read_archive(archive_dir) if archive_dir is not None else None
    client = TqdataClient(username, password, intervals=intervals)
    try:
        if not client.login():
            raise RuntimeError("无法连接天勤行情服务。")
        client.query_contracts()
        client.query_all_history(previous)
        snapshot = client.snapshot()
        snapshot["data_time"] = client.last_complete_minute_end(snapshot["date"])
    finally:
        client.close()
    if archive_dir is not None:
        write_archive(archive_dir, client.archive)
    return snapshot


def send_summary(config, snapshot):
    from converter import Coverter
    from email_client import Email

    table = Coverter.df2md(summary_dataframe(snapshot))
    html = Coverter.add_html_header(Coverter.md2html(table), TITLE)
    email = Email(config["account"], config["password"], config["smtp_host"], config["smtp_port"])
    email.send_html(config["receivers"], TITLE, Coverter.add_timestamp(html))
    logger.info("邮件已发送。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML 配置路径")
    parser.add_argument("--output", type=Path, help="只生成独立 HTML 报表到此路径")
    parser.add_argument("--demo", action="store_true", help="使用本地示例数据生成页面")
    parser.add_argument("--archive", type=Path, help="读取并增量更新此目录中的日线 CSV")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)

    try:
        config = load_config(args.config, required=args.config is not None)
        source = config.get("tqsdk", {})
        intervals = normalize_intervals(source.get("intervals", DEFAULT_INTERVALS))

        if args.demo:
            from demo import demo_snapshot

            snapshot = demo_snapshot(intervals)
        else:
            snapshot = collect_snapshot(source, intervals, args.archive)

        output = args.output
        if args.demo:
            output = output or Path("site/index.html")
        elif output is None and config.get("html", {}).get("enable", True):
            html_config = config.get("html", {})
            output = Path(html_config.get("path", ".")) / html_config.get("filename", "output.html")

        if output is not None:
            write_dashboard(output, snapshot)
            logger.info("%s 的报表已保存至 %s，覆盖 %d/%d 个品种。", snapshot["date"], output,
                        len(snapshot["rows"]), snapshot["expected"])
        if not args.demo and args.output is None and config.get("email", {}).get("enable", False):
            send_summary(config["email"], snapshot)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
