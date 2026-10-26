function test_binary_loop()
%TEST_BINARY_LOOP  P6b gate: the binary codec is exact and faster.
%
%   test_binary_loop
%
% examples/sad_binary_loop.slx is examples/sad_loop.slx with the codec popup
% of every block set to 'binary'.  The eval/commit rollback then copies a
% fixed-size snapshot instead of formatting and parsing the text blob; the
% trajectory must be identical and the run must be measurably faster.
%
% Two checks:
%
%   1. the full P6 parity gate, with the codec asserted to be 'binary' on all
%      six blocks (test_loop('sad_binary_loop', 'binary'));
%   2. the wall time of a 120 s run against the text-codec model, same machine
%      and same session.  The gate is 0.7x: the measured ratio is ~4x, and a
%      regression to the text codec would land at ~1.0.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    bin = fullfile(root, 'Matlab', 'examples', 'sad_binary_loop.slx');
    txt = fullfile(root, 'Matlab', 'examples', 'sad_loop.slx');
    if ~exist(bin, 'file')
        error('sad:testBinaryLoop:missing', ...
              'examples/sad_binary_loop.slx is missing. Run make_binary_loop first.');
    end

    fprintf('\n=== P6b: the binary codec loop ===\n');

    % ---- 1. parity, identical to the text loop ---------------------------
    w_bin_parity = test_loop('sad_binary_loop', 'binary'); %#ok<NASGU>

    % ---- 2. same 120 s scenario, text vs binary --------------------------
    load_system(txt);
    load_system(bin);
    cleanup = onCleanup(@() close_all()); %#ok<NASGU>

    tic; sim('sad_loop');        w_txt = toc;
    tic; sim('sad_binary_loop'); w_bin = toc;
    ratio = w_txt / w_bin;

    fprintf('  wall   : text %.3f s, binary %.3f s (%.1fx)\n', ...
            w_txt, w_bin, ratio);
    fprintf('  step   : text %.0f us, binary %.0f us\n', ...
            1e6 * w_txt / 1201, 1e6 * w_bin / 1201);

    if w_bin > 0.7 * w_txt
        error('sad:testBinaryLoop:slow', ...
              'the binary codec ran at %.3f s vs %.3f s for text (ratio %.2f)', ...
              w_bin, w_txt, ratio);
    end

    fprintf('  PASS   : binary codec is exact and %.1fx faster per run\n', ratio);
end

function close_all()
    if bdIsLoaded('sad_loop'),        close_system('sad_loop', 0); end
    if bdIsLoaded('sad_binary_loop'), close_system('sad_binary_loop', 0); end
end
