"""ChatChat Pro command-line entry point."""

from __future__ import annotations

import json

import click

from chatchat_pro.doctor import run_doctor


@click.group(help="ChatChat Pro 本机开发工具")
def main() -> None:
    """Run ChatChat Pro management commands."""


@main.command("doctor", help="检查 Python、安装状态与上游模块导入")
def doctor_command() -> None:
    """Print secret-free diagnostics and use the exit code for automation."""

    report = run_doctor()
    click.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise click.exceptions.Exit(1)


if __name__ == "__main__":
    main()
