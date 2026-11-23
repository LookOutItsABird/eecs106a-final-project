# D.U.M.-E. III
![D.U.M.-E.](docs/images/DUM-E.png)

## Overview
EECS/ME C106A final project for Wilfred Gonzalez, Akira Murata, Zoe Petty, Amrik Verma

## Adding the Repository onto your Computer
- In terminal, navigate to whichever folder you want to add repository to
- git clone https://github.com/LookoutItsABird/eecs106a-final-project.git

## Creating a Branch
- git branch name-of-branch (creates branch)
- git push -u origin name-of-branch (publishes the branch to GitHub)

## Working with Different Branches
- git fetch (view changes made so far by teammates for a branch, WITHOUT it changing your own work)
- git branch (lists local branches, current branch indicated by *)
- git branch -a (lists local AND remote branches)
- git switch name-of-branch (switches to existing branch)
- git restore --source name-of-other-branch -- name-of-file (adds file from another branch onto yours)
- git restore --source name-of-other-branch -- grandparent-folder/parent-folder/folder (adds folder from another branch onto yours)

## Editing in a Specific Branch
- git pull
- git add .
- git commit -m "describe changes here"
- git push
