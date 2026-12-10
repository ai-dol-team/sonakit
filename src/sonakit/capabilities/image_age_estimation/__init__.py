from sonakit.core.capabilities import CapabilityModule

from .router import router
from .service import validate_runtime

MODULE = CapabilityModule(
    name="image_age_estimation",
    description="Estimate the age of each detected person in an image.",
    prefix="/image/age",
    router=router,
    tags=("Image Age Estimation",),
    validate_runtime=validate_runtime,
)
capability = MODULE
module = MODULE

__all__ = ["MODULE", "capability", "module", "router"]
