"""
Sphinx configuration for the voxel documentation.
"""

import inspect
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

project = 'Voxel'
copyright = 'Andrew Hoopes'
html_title = 'Voxel'
html_baseurl = 'https://voxel.voxpack.io/'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.intersphinx',
    'myst_parser',
    'sphinx_copybutton',
]

# markdown sources with $-delimited math
myst_enable_extensions = ['dollarmath', 'colon_fence']
myst_heading_anchors = 3

# api rendering, with single backticks as inline code
default_role = 'literal'
autodoc_member_order = 'bysource'
autodoc_preserve_defaults = True
autodoc_typehints = 'signature'
autoclass_content = 'class'
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'torch': ('https://docs.pytorch.org/docs/stable', None),
    'numpy': ('https://numpy.org/doc/stable', None),
}

html_theme = 'pydata_sphinx_theme'
html_static_path = ['_static']
templates_path = ['_templates']
html_favicon = '_static/favicon.svg'
html_show_sourcelink = False
html_copy_source = False
html_css_files = ['custom.css']
html_sidebars = {'**': ['sidebar-nav-full']}

html_theme_options = {
    'logo': {
        'text': 'Voxel',
        'image_light': '_static/logo-light.svg',
        'image_dark': '_static/logo-dark.svg',
    },
    'icon_links': [
        {'name': 'GitHub', 'url': 'https://github.com/dalcalab/voxel', 'icon': 'fa-brands fa-github'},
    ],
    'navbar_align': 'left',
    'navbar_center': [],
    'navbar_end': ['theme-switcher', 'navbar-icon-links'],
    'secondary_sidebar_items': {'**': ['page-toc'], 'index': []},
    'show_toc_level': 2,
    'show_prev_next': False,
    'back_to_top_button': False,
    'footer_start': ['copyright'],
    'footer_end': [],
    'pygments_light_style': 'default',
    'pygments_dark_style': 'default',
    'analytics': {'google_analytics_id': 'G-QDT3X14ECB'},
}


def trim_signature(app, what, name, obj, options, signature, return_annotation):
    """
    Drop parameter annotations from signatures, keeping return annotations.
    """
    if signature is None:
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if what == 'method' and params and params[0].name in ('self', 'cls'):
        params = params[1:]
    params = [p.replace(annotation=inspect.Parameter.empty) for p in params]
    trimmed = sig.replace(parameters=params, return_annotation=inspect.Signature.empty)
    return str(trimmed), return_annotation


def docstring_math(app, what, name, obj, options, lines):
    """
    Turn markdown-style $...$ math in docstrings into rst math roles.
    """
    for i, line in enumerate(lines):
        lines[i] = re.sub(r'\$([^$\n]+?)\$', r':math:`\1`', line)


def setup(app):
    """
    Register the autodoc hooks.
    """
    app.connect('autodoc-process-signature', trim_signature)
    app.connect('autodoc-process-docstring', docstring_math)
