function make_binary_loop(varargin)
%MAKE_BINARY_LOOP  Generate examples/sad_binary_loop.slx.
%
% The same six-block model as examples/sad_loop.slx, with the codec popup of
% every block set to 'binary'.  The only difference is the eval/commit
% rollback: instead of formatting and parsing the SimState text blob (the star
% tracker alone prints 6 760 characters on every eval and every commit), the
% block copies a fixed-size snapshot.  The numbers are bit-identical.
%
%   make_binary_loop
%   make_binary_loop('Run', true)
%   make_binary_loop('StopTime', 11600)
%
% The model is generated, not hand-edited: examples/make_loop.m builds both.
% Run Matlab/build/sad_build.m and Matlab/lib/make_library.m first.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    file = fullfile(root, 'Matlab', 'examples', 'sad_binary_loop.slx');
    make_loop(varargin{:}, 'Codec', 'binary', 'FileName', file);
end
