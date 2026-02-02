import matplotlib.pyplot as plt


def show_feature(feature, title="Feature Map"):
    fmap = feature[0][0]  # batch=0, channel=0
    plt.imshow(fmap, cmap="viridis")
    plt.title(title)
    plt.axis("off")
    plt.show()
