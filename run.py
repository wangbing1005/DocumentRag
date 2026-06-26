"""服务入口:启动 uvicorn。

用法:
    py run.py
等价于:
    py -m uvicorn app.core.app_factory:create_app --factory --host <API_HOST> --port <API_PORT>
"""
from __future__ import annotations

import uvicorn

from app.config import get_config


def main() -> None:
    config = get_config()
    uvicorn.run(
        "app.core.app_factory:create_app",
        factory=True,
        host=config.api.host,
        port=config.api.port,
        workers=1,
        reload=False,
    )


if __name__ == "__main__":
    main()
