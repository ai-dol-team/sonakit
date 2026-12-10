from sonakit.core.capabilities import CapabilityModule

from .router import router
from .service import validate_runtime

MODULE = CapabilityModule(
    name="image_age",
    description="Estimate minor risk in detected faces with verified local offline models.",
    prefix="/image/age",
    router=router,
    tags=("Image Age",),
    validate_runtime=validate_runtime,
)
capability = MODULE
module = MODULE

__all__ = ["MODULE", "capability", "module", "router"]
