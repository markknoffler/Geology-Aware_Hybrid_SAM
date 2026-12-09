from PIL import Image

# Open the main_example.png
img = Image.open('main_example.png')

# The image is the full page screenshot. 
# It has a title, and then the figure.
# Let's crop the figure. We can eyeball the coordinates or look at the image visually.
# Wait, I don't know the exact pixel coordinates.
# I can just crop the top part out.
# Or better, the user said "i am talking about this figure @[main_example.png]" - they meant I can just use main_example.png directly as the image, but it has the title in it. 
# But wait, looking at main_example.png, the top part is the title, and the bottom part is the abstract.
# If I use it directly, the abstract and title will be duplicated!
