"""ChatChat Pro command-line entry point."""

from __future__ import annotations

import json
from datetime import timedelta

import click
import uvicorn

from chatchat_pro.config.settings import get_settings
from chatchat_pro.doctor import run_doctor
from chatchat_pro.domain.tenancy import Identity
from chatchat_pro.runtime import _jwt_secret, initialize_local_data
from chatchat_pro.tenancy.auth import JWTAuthenticator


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


@main.command("init-local", help="初始化本机 SQLite、目录和公开演示数据")
def init_local_command() -> None:
    click.echo(
        json.dumps(initialize_local_data(), ensure_ascii=False, indent=2)
    )


@main.command("issue-demo-token", help="签发短期本机演示 JWT")
def issue_demo_token_command() -> None:
    settings = get_settings()
    authenticator = JWTAuthenticator(_jwt_secret(settings))
    identity = Identity(
        tenant_id=settings.demo_tenant_id,
        user_id=settings.demo_user_id,
        auth_method="jwt",
    )
    click.echo(
        authenticator.issue_token(
            identity,
            expires_in=timedelta(minutes=settings.access_token_minutes),
        )
    )


@main.command("serve", help="启动 ChatChat Pro local-lite API")
@click.option("--host", default=None, help="监听地址")
@click.option("--port", default=None, type=int, help="监听端口")
def serve_command(host: str | None, port: int | None) -> None:
    settings = get_settings()
    uvicorn.run(
        "chatchat_pro.runtime:create_app",
        host=host or settings.server_host,
        port=port or settings.server_port,
        factory=True,
    )


if __name__ == "__main__":
    main()
