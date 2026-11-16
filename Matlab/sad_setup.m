function sad_setup(varargin)
%SAD_SETUP  Put the SAD block, its MEX files and its library on the path.
%
%   sad_setup               % do it, and report what was found
%   sad_setup('Quiet',true) % do it silently (used by model callbacks)
%
% Call this once per MATLAB session before using the block:
%
%   sad_setup
%   open_system('Matlab/examples/sad_demo.slx')   % or drag from sad_lib
%
% It adds two folders, and only those two:
%
%   Matlab/bin     the built MEX files (sfun_sad_block, sad_config_default)
%   Matlab/lib     sad_lib.slx, the masked library block
%
% Nothing else is added to the path, so this cannot shadow a user function.

    p = inputParser;
    p.addParameter('Quiet', false, @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});
    quiet = logical(p.Results.Quiet);

    root = fileparts(fileparts(mfilename('fullpath')));
    bin  = fullfile(root, 'Matlab', 'bin');
    lib  = fullfile(root, 'Matlab', 'lib');

    addpath(bin);
    addpath(lib);

    if quiet
        return;
    end

    fprintf('SAD setup\n');
    fprintf('  root : %s\n', root);
    fprintf('  bin  : %s\n', bin);
    [ok, missing] = mex_status(bin);
    if ok
        fprintf('         sfun_sad_block.%s, sad_config_default.%s\n', mexext, mexext);
    else
        fprintf('         MISSING: %s\n', strjoin(missing, ', '));
        fprintf('         run: cd(''%s''); sad_build\n', fullfile(root, 'Matlab', 'build'));
    end
    fprintf('  lib  : %s\n', lib);
    if exist(fullfile(lib, 'sad_lib.slx'), 'file')
        fprintf('         sad_lib.slx (9 blocks: SAD Plant + ACS and the 8 components)\n');
    else
        fprintf('         sad_lib.slx MISSING: run make_library (cd %s)\n', lib);
    end
    fprintf('  MATLAB %s, %s\n', version('-release'), computer('arch'));
end

function [ok, missing] = mex_status(bin)
    missing = {};
    for m = {'sfun_sad_block', 'sad_config_default'}
        if ~exist(fullfile(bin, [m{1} '.' mexext]), 'file')
            missing{end + 1} = m{1}; %#ok<AGROW>
        end
    end
    ok = isempty(missing);
end
