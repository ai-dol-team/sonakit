from sonakit.core.capabilities import CapabilityModule

from .router import router
from .service import validate_runtime

MODULE = CapabilityModule(
    name="image_minor_detection",
    description="Screen detected faces in a photo for possible minors using local models.",
    prefix="/image/minors",
    router=router,
    tags=("Image Minor Detection",),
    validate_runtime=validate_runtime,
)
capability = MODULE
module = MODULE

__all__ = ["MODULE", "capability", "module", "router"]
