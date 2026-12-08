import os
from vlm.itm.blip2itm import BLIP2ITMClient

itmclient = BLIP2ITMClient(port=int(os.environ.get("VLM_PORT_BASE", 12181)) + 1)

def get_itm_message_cosine(rgb_image, label, room):
    if room != "everywhere":
        txt = f"Seems like there is a {room} or a {label} ahead?"
    else:
        txt = f"Seems like there is a {label} ahead?"
    cosine = itmclient.cosine(rgb_image, txt)
    return cosine