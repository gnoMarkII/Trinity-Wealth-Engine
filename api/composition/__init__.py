"""What ``api.dependencies`` puts together: readers of stored data, the NotebookLM exports and the tools of Hermes.

``api.dependencies`` stays the only entrance: everybody asks it, nobody imports from here. A part that needs
something else from the wiring asks for it when it runs (``entrance.wiring()``), so what a test puts in its place counts.
"""
