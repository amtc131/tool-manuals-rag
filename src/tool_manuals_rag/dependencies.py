"""Injection points used by the controllers.

Each alias is an Annotated type, so a controller declares what it needs
(`settings: SettingsDep`) and FastAPI resolves it. Keeping the aliases here
means controllers never import the construction logic themselves.
"""

from typing import Annotated

from fastapi import Depends

from tool_manuals_rag.config import Settings, get_settings

SettingsDep = Annotated[Settings, Depends(get_settings)]
