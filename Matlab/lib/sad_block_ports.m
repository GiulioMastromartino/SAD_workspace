function [ins, outs] = sad_block_ports(root, key)
%SAD_BLOCK_PORTS  Port names and widths of one library block, from its source.
%
%   [ins, outs] = sad_block_ports(root)          % the ACS block
%   [ins, outs] = sad_block_ports(root, 'sun')   % any key from sad_block_kinds
%
% The `PortSpec` tables in `simulink/blocks/sfun_sad_block.c` are the single
% source of port names, widths and order: they drive the ABI packing, the
% library wrapper, and the tests.  Reading them here means no second list can
% drift; `contract/BLOCKS.md` §6.1 is the human-readable copy.
%
% ins/outs are Nx2 cell arrays: {name, width}.  Order is port order.

    if nargin < 1 || isempty(root)
        root = fileparts(fileparts(mfilename('fullpath')));
    end
    if nargin < 2 || isempty(key)
        key = 'acs';
    end

    K = sad_block_kinds();
    i = find(strcmp({K.key}, key), 1);
    if isempty(i)
        error('sad:ports:kind', 'unknown block key ''%s'' (have: %s)', ...
              key, strjoin({K.key}, ', '));
    end

    file = fullfile(root, 'Matlab', 'simulink', 'blocks', 'sfun_sad_block.c');
    text = fileread(file);

    ins  = parse_array(text, K(i).in, file);
    outs = parse_array(text, K(i).out, file);
end

function t = parse_array(text, name, file)
% Extracts the initialised rows of one table, e.g.
%   {"F_ext_b",  3, SAD_SL_U_F_EXT},
    body = regexp(text, [name '\[\]\s*=\s*\{([\s\S]*?)\};'], 'tokens', 'once');
    if isempty(body)
        error('sad:ports:parse', 'cannot find the table %s in %s', name, file);
    end
    tok = regexp(body{1}, '\{"(\w+)",\s*(\d+),\s*SAD_SL_\w+\}', 'tokens');
    t = cell(numel(tok), 2);
    for i = 1:numel(tok)
        t{i, 1} = tok{i}{1};
        t{i, 2} = str2double(tok{i}{2});
    end
    if isempty(t)
        error('sad:ports:parse', 'table %s in %s has no rows', name, file);
    end
end
