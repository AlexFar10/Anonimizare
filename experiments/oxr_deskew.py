import oxr, deskew
def run(path, out, blocks=False):
    return oxr.run(path, out, pre=lambda im: deskew.deskew_page(im, local=True))
