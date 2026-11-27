from sonakit.core.capabilities import CapabilityModule

from .router import router
from .service import validate_runtime

MODULE = CapabilityModule(
    name="image_nudity",
    description="Detect body regions and black out selected regions using local NudeNet inference.",
    prefix="/image/nudity",
    router=router,
    tags=("Image Nudity",),
    validate_runtime=validate_runtime,
)
capability = MODULE
module = MODULE

__all__ = ["MODULE", "capability", "module", "router"]
