# This file makes scripts/ a Python package so that setuptools'
# packages.find include=["scripts*"] actually collects it when the repo is
# installed in editable mode (pip install -e .).  The scripts themselves are
# not meant to be imported as a library; they are standalone entry-points that
# the installer copies into $HERMES_HOME/scripts/.
