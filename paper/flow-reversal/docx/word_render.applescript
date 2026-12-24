-- Usage: osascript word_render.applescript <in.docx> <out.pdf or -> <update|save|keep>
-- Opens the document in Microsoft Word. With "update", the tables of contents
-- are updated (twice, so that the page numbers are final) and the document is
-- saved. With "save" the document is saved as it is. With a PDF path, the
-- document is exported as PDF. The document is closed again; other open
-- documents are left alone.
-- Word sometimes refuses a command while it is still laying out a document,
-- so every step is retried for a while.
on run argv
	set inPath to item 1 of argv
	set outPath to item 2 of argv
	set doUpdate to (item 3 of argv is "update")
	set inAlias to (POSIX file inPath) as alias
	set inHFS to inAlias as text
	set msg to "ok"
	set lastErr to ""
	with timeout of 840 seconds
		tell application "Microsoft Word"
			open inAlias
			set d to missing value
			repeat 90 times
				try
					repeat with i from 1 to (count of documents)
						if (full name of document i as text) is inHFS then set d to document i
					end repeat
				end try
				if d is not missing value then exit repeat
				delay 1
			end repeat
			if d is missing value then error "the document did not open"
			delay 2
			if doUpdate then
				set n to -1
				repeat 30 times
					try
						set n to count of tables of contents of d
						exit repeat
					on error
						delay 1
					end try
				end repeat
				if n < 0 then error "the tables of contents could not be read"
				repeat 2 times
					repeat with i from 1 to n
						set done to false
						repeat 30 times
							try
								update (table of contents i of d)
								set done to true
								exit repeat
							on error
								delay 1
							end try
						end repeat
						if not done then error "a table of contents could not be updated"
					end repeat
					delay 1
				end repeat
				set done to false
				repeat 30 times
					try
						save d
						set done to true
						exit repeat
					on error
						delay 1
					end try
				end repeat
				if not done then error "the document could not be saved"
				set msg to msg & ", tables of contents updated: " & n
			end if
			if (item 3 of argv is "save") then
				set done to false
				repeat 30 times
					try
						save d
						set done to true
						exit repeat
					on error
						delay 1
					end try
				end repeat
				if not done then error "the document could not be saved"
				set msg to msg & ", saved"
			end if
			if outPath is not "-" then
				set outHFS to my hfsPath(outPath)
				set done to false
				repeat 30 times
					try
						-- "save as" is only accepted for the active document
						if (full name of active document as text) is not inHFS then error "not the active document"
						save as active document file name outHFS file format format PDF
						set done to true
						exit repeat
					on error errm
						set lastErr to errm
						delay 1
					end try
				end repeat
				if not done then error "the PDF export failed: " & lastErr
				set msg to msg & ", pdf written"
			end if
			repeat 30 times
				try
					close d saving no
					exit repeat
				on error
					delay 1
				end try
			end repeat
		end tell
	end timeout
	return msg
end run

on hfsPath(p)
	return (POSIX file p) as text
end hfsPath
