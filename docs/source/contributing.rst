Contribute to QuantEcon.py
==========================

If you would like to contribute to `QuantEcon.py <https://github.com/QuantEcon/QuantEcon.py>`_,
a good place to start is the `project issue tracker <https://github.com/QuantEcon/QuantEcon.py/issues>`_.

Set up a development environment
--------------------------------

We recommend developing QuantEcon.py inside an isolated environment, so that you can work against your
development version of the package without disturbing the Python environment your other work depends on.

The repository ships a conda ``environment.yml`` (named ``qe``) that contains the scientific stack along
with the development tools (``pytest``, ``flake8`` and ``flit``). To clone the repository and create and
activate the environment:

.. code:: bash

    git clone https://github.com/QuantEcon/QuantEcon.py
    cd QuantEcon.py
    conda env create -f environment.yml
    conda activate qe

QuantEcon.py uses `flit <https://flit.pypa.io>`_ as its build backend. Install your development copy in
editable mode so that changes to the source are picked up immediately:

.. code:: bash

    flit install --symlink

You can learn more about `managing conda environments here
<https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html>`_.

Write tests
-----------

All functions and methods contributed to QuantEcon.py should be paired with tests to verify that they
are functioning correctly.

Run the test suite with `pytest <https://docs.pytest.org>`_:

.. code:: bash

    pytest quantecon/

We also check code style with `flake8 <https://flake8.pycqa.org>`_. To run the same checks as
continuous integration:

.. code:: bash

    flake8 --select=F401,F405,E231 quantecon

Write documentation
--------------------

We try to maintain a simple and consistent format for inline documentation, known in the Python world as
docstrings.

The format we use is known as `numpydoc <https://numpydoc.readthedocs.io/en/latest/format.html>`_.

It was developed by the numpy and scipy teams and is used in many popular packages.

Adhering to this standard helps us

*   Provide a sense of consistency throughout the library
*   Give users instant access to necessary information at the interpreter prompt (either via the built-in
    Python function ``help(object_name)`` or the Jupyter ``object_name?``)
*   Easily generate a reference manual using sphinx's autodoc and apidoc

It is always useful to build the docs locally before opening a pull request, so that you can check how
your docstrings render in HTML. The documentation is built with `Sphinx <https://www.sphinx-doc.org>`_:

.. code:: bash

    pip install -r docs/rtd-requirements.txt
    cd docs
    make html

The rendered pages are written to ``docs/build/html``. Once you open a pull request, a preview of the
documentation is also built automatically by `Read the Docs <https://readthedocs.org>`_ and linked from
the pull request checks.

Code of AI Use
--------------

QuantEcon welcomes AI-assisted contributions under its Code of AI Use,
`QEP-5 <https://github.com/QuantEcon/qeps/blob/main/qeps/qep-0005-code-of-ai-use.md>`_. The Code asks that
a human chooses the task, reads the result and answers review on it, and that every pull request says
whether AI tools were used.

**Disclose in one line.** Put one ``Assisted-by:`` line in the pull-request description or in a commit
message:

- ``Assisted-by: Claude Code (Claude Fable 5.1)`` when AI tools meaningfully contributed to the code,
  tests or text, naming the tool and the model;
- ``Assisted-by: none`` when they did not.

A ``Co-Authored-By:`` trailer that a tool adds to a commit on its own, as Claude Code and Copilot do,
also counts. The line is a marker, not a narrative: it names what was used, not what it did. Opening a
pull request confirms that a human chose the task, read the result, and will answer review on it.

**If the line is missing.** On a pull request from outside the organisation, an automated comment asks
for the line and a reply, once, and applies the ``author-response`` label. Nothing is blocked; a
maintainer reads the reply.

The Code also asks that issues labelled ``good first issue`` are worked without AI tools.

Multi-phase projects and releases
---------------------------------

Some improvements are too large for a single pull request — for example a compatibility campaign that
touches CI, library code and packaging. We organise this kind of work as follows (the JupyterLite/WASM
browser-support campaign, `#925 <https://github.com/QuantEcon/QuantEcon.py/issues/925>`_, is the
reference example):

- **Track the work on GitHub.** Open an umbrella issue holding the plan, with one sub-issue per
  deliverable, all grouped under a milestone. Write enough context into the issue bodies that the
  issues themselves are the durable record.

- **Merge to** ``main`` **as you go — do not use long-lived feature branches.** Each pull request
  should be small, individually reviewed, green in CI and safe to release on its own. Integration
  branches rot as ``main`` moves, their pull requests bypass the required CI contexts configured for
  ``main``, and workflows only become ``workflow_dispatch``-able once they exist on the default
  branch.

- **Keep** ``main`` **releasable after every merge.** Publishing to PyPI is automated on ``v*`` tags,
  so anything merged can ship at any time. Library changes must leave default behaviour unchanged
  unless that change is the reviewed purpose of the pull request. CI and test scaffolding (workflows,
  the ``ci/`` directory) is not part of the shipped package, so it can land freely.

- **Cut an intermediate release when a later phase depends on shipped fixes.** Downstream consumers
  (conda-forge, emscripten-forge, the lecture repositories) only see released versions, so don't hold
  the release until a campaign is finished — release as soon as the milestone's library fixes have
  landed, and treat the milestone as the release checklist.


When cutting a release, update ``CITATION.cff`` so the top-level
``version`` and ``date-released`` fields match the tag being published.
Citation exporters use those fields for the software snapshot; the
``preferred-citation`` block remains the JOSS article and should not be
edited as part of a routine release. Also verify that ``requires-python``,
the Python trove classifiers, the CI matrix, ``docs/rtd-requirements.txt``,
and the dependency floors in ``pyproject.toml`` still agree whenever
supported Python versions or minimum dependencies change.

Further questions
-----------------

We encourage you to reach out to the `QuantEcon team <https://quantecon.org/team>`_ or open an issue on
the `project issue tracker <https://github.com/QuantEcon/QuantEcon.py/issues>`_ if you have any further
questions.
