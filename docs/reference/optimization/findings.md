# Findings

The findings package contains the contract of a finding, the channel through which findings speak about a template
(`advise_space` in `steerability.optimization.space` uses it before a study exists), the `LoRACapacity` finding, and
the record and report of what a run was told. The `AdvisedProposer` that proposes advised values is in
`steerability.optimization.search.proposers`.

::: steerability.optimization.findings
    handler: python
    options:
        show_if_no_docstring: true
        show_source: true
        show_root_heading: true
        docstring_style: google
        show_root_full_path: true
        show_object_full_path: false
        separate_signature: false
        inherited_members: false
        show_submodules: true
        show_symbol_type_heading: true
        show_symbol_type_toc: true
        filters:
          - "!^_"
