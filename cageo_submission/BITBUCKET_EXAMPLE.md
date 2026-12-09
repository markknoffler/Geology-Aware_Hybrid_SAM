Skip to:
Banner
Top Bar
Sidebar
Main Content
Atlassian uses cookies to improve your browsing experience, perform analytics and research, and conduct advertising. Accept all cookies to indicate that you agree to our use of cookies on your device. Atlassian cookies and tracking notice
, (opens new window)
Preferences
Only necessary
Accept all
Collapse sidebar
Bitbucket
Help
6
Log in
For you
Recent
Pull requests
Repositories

Recent

Toggle navigation for wlcount
wlcount
Source
Commits
Branches
Pull requests
Merge queues
Packages
Pipelines
Tests
Beta
Deployments
Jira work items
Security
Downloads
View all repositories
Projects
Customize sidebar
Resize panel
Fabio
wlcount
wlcount
Pull requests
Clone
Repository actions

Semi-automatic laminae counting in raster images based on dynamic time warping and wavelet transform.

master

Filter files
Files
/
Name	Size	Last commit	Message

__pycache__
		
2021-09-21
	
correction in text msgs


build
		
2021-09-21
	
correction in text msgs


dist
		
2021-09-21
	
correction in text msgs


.gitignore
	643 B	
2021-06-17
	
new executable created with Pyinstaller


README.md
	3.47 KB	
2022-06-30
	
edited readme.md


qrcode.png
	551 B	
2022-06-30
	
added tutorial video QR code


test_image.tif
	1.91 MB	
2021-06-17
	
new executable created with Pyinstaller


test_image.tif.npy
	15.74 KB	
2021-11-10
	
new test and video tutorial


test_image.tif.pdf
	1.75 MB	
2021-11-10
	
new test and video tutorial


test_image.tif_counts.dat
	1.56 KB	
2021-11-10
	
new test and video tutorial


test_image.tif_im.npy
	3.81 MB	
2021-11-10
	
new test and video tutorial


test_image.tif_pic.npy
	3.81 MB	
2021-11-10
	
new test and video tutorial


todo.txt
	19 B	
2021-06-17
	
new executable created with Pyinstaller


wlcount.spec
	905 B	
2021-09-16
	
added dialog for moving-average preprocessing, new executables, minor errors corrected.


wlcount_gui.py
	15.54 KB	
2021-09-21
	
correction in text msgs


wlcount_gui.spec
	913 B	
2021-07-05
	
updated win64 exe using pyinstaller from wine


wlcount_thumb.png
	474.17 KB	
2022-06-30
	
added thumbnail


wlcount_tutorial.mp4
	45.02 MB	
2021-11-10
	
added video tutorial
Directory count: 3; file count: 15; path: root
README.md
WLCOUNT

What is this repository for?

WLCOUNT is a software for semi-automatic laminae count in raster images based on Dynamic Time Warp and Wavelet Transform.

*** Please cite the software as: *** Oriani F., Treble P. C., Baker A., Mariethoz G., WlCount: Geological lamination detection and counting using an image analysis approach, Computers & Geoscience, https://doi.org/10.1016/j.cageo.2022.105037

How do I get set up?

See the tutorial video: https://odysee.com/@Fabio:d7/wlcount_tutorial:3?r=CrZbidUqeeBLeyCokTWSSM6bemSKux1p or follow the instructions: Copy the repository folder (*** Downloads *** from the menu on the left of this page) in Windows 64bit. In alternative use any other machine with python3 installed. If using the non-compiled python script, satisfy the dependencies listed.

Usage

1) Choose one of the following:

For Win64 users: go in the dist directory and double click on wlcount_gui.exe or, from a terminal, cd to wlcount/dist and type wlcount_alpha_gui.exe.
For other users with python3: from a terminal launch python wlcount_gui.py.

2) After some seconds a dialog window opens to select the image to be analysed. For testing purposes choose test_image.tif from the wlcount_alpha folder.

3) A dialog window appears asking if you want to use a previous allignment: if it is the first time you perform the analysis in this location, choose no. Otherwise choose yes to reuse the image allignment files previously created and save computational time (see OUTPUT FILES below).

4) When the image appears, draw a west-east section in the wavelet image to perform the count. To do this, draw at least 2 pilot points from left to right in the wavelet image (bottom graph) using the mouse pointer:

left click = draw a new point
right click = cancel the previous point
ctrl+r = cancel and restart the current section
enter button = automatically draw the section among the points and perform the count. The count appears in the central image legend.

5) repeat point 4) to make other counts. ctrl+e to end the analysis or close the image to abort the count.

6) The program ends displaying the counts in the terminal and creating the output files in the image folder.

OUTPUT FILES (in the same image folder):

<image_name>.pdf --> display the image of the counts
<image_name>.npy --> image allignment file (reusable)
<image_name>_pic.npy --> image allignment file (reusable)
<image_name>_counts.dat --> dat file containing the 0/1 time series of all counts performed. They have the same length of the x axis of the image: 1 corresponds to the center of a lamina counted and 0 everywhere else.
Who do I talk to?

Fabio Oriani, University of Lausanne
*** fabio <dot> oriani <at> protonmail.com ***

License

Copyright (C) 2021 Fabio Oriani This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version. This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

0 builds