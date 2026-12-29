find_program(GLSLANG_VALIDATOR glslangValidator)

function(bbake_compile_shader input_glsl output_spv out_list_var)
    if(NOT GLSLANG_VALIDATOR)
        message(STATUS "Bbake: glslangValidator not found; skipping SPIR-V compile for ${input_glsl}")
        return()
    endif()

    get_filename_component(out_dir "${output_spv}" DIRECTORY)
    file(MAKE_DIRECTORY "${out_dir}")

    add_custom_command(
        OUTPUT "${output_spv}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 "${input_glsl}" -o "${output_spv}"
        DEPENDS "${input_glsl}"
        COMMENT "Compiling GLSL shader -> SPIR-V: ${output_spv}"
        VERBATIM
    )

    set(current_list ${${out_list_var}})
    list(APPEND current_list "${output_spv}")
    set(${out_list_var} "${current_list}" PARENT_SCOPE)
endfunction()
