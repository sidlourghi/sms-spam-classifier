"""Online demo: the tested models only. Voting is off, and no message is saved.

Usage: streamlit run online/streamlit_app.py
"""

from smsspam.app import main

main(online=True)
