FEATURES = {}


def hook_fn(name):
    def hook(module, input, output):
        FEATURES[name] = output.detach().cpu()

    return hook


def clear_features():
    FEATURES.clear()
